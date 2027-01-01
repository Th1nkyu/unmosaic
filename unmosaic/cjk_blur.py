"""Calibrate and decode continuous blur with overlapping fixed-advance glyphs."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from unmosaic.kernel import blur_expectation, prepare_blur, repeated_box_blur, score_residual, to_luma
from unmosaic.lattice import (
    _cjk_point_fonts, _cjk_priors, _decode_cjk_box_mean_final, _load_top_cjk_chars,
    _merge_cjk_slot_and_seq_positions,
)
from unmosaic.mean_fit import MeanFit
from unmosaic.rescorer import SentenceRescorer, build_rescorer, rescore_with_physical_gate
from unmosaic.native import MODEL_EXACT, cjk_slot_batch
from unmosaic.raster import get_alphabet, get_variants, render_line, render_sprite_bank
from unmosaic.schema import CandidateResult, DegradationSpec, RegionBox, RegionResult


def estimate_blur_params(
    target: np.ndarray, *, font_path: Path, size: int | None = None, sigma: float | None = None, count: int | None = None,
) -> tuple[int, float, int, float, float, float, int, int]:
    """Estimate (size, sigma, count, x, baseline, advance, fg, bg) from a blurred single line."""
    arr = to_luma(target)
    h, w = arr.shape
    if float(np.median(arr)) >= 127.0:
        bg, fg = int(round(float(np.clip(np.percentile(arr, 98), 128.0, 255.0)))), 0
    else:
        bg, fg = int(round(float(np.clip(np.percentile(arr, 2), 0.0, 40.0)))), 255
    ink = np.abs(arr - float(bg)) > max(10.0, abs(float(bg - fg)) * 0.12)
    rows, cols = np.where(ink.any(axis=1))[0], np.where(ink.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        es = int(size) if size is not None else max(16, int(round(h * 0.65)))
        eg = float(sigma) if sigma is not None else 2.5
        return es, eg, int(count) if count is not None else max(1, int(round(w / max(1, es)))), 4.0, h * 0.75, float(es), fg, bg
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    if sigma is None:
        gx = np.abs(np.diff(arr[y0:y1, :], axis=1))
        max_g = float(gx.max()) if gx.size else 1.0
        est_sigma = round(float(np.clip(max(1.0, abs(float(bg - fg))) / (math.sqrt(2.0 * math.pi) * max(1.0, max_g)), 0.8, 6.0)) * 2.0) / 2.0
    else:
        est_sigma = float(sigma)
    est_size = int(size) if size is not None else max(12, min(96, int(round((y1 - y0) - 1.5 * est_sigma))))
    est_adv = float(est_size)
    est_count = int(count) if count is not None else max(1, int(round(max(1.0, float(x1 - x0) - 2.0 * est_sigma) / est_adv)))
    return est_size, est_sigma, est_count, max(0.0, float(x0) + est_sigma), float(y0 + (y1 - y0) * 0.78), est_adv, fg, bg


def _layout_scores(obs, xs, ys, bank, adv, positions, count, support):
    sp, _, _, _, _, by, xp = bank
    x, base = np.asarray(positions, dtype=np.int32).T
    costs, _, _ = cjk_slot_batch(
        obs, xs, ys, sp, by, xp, adv, -x, base, np.full(len(x), count, dtype=np.int32),
        model=MODEL_EXACT, box_mean_w=support, k_slot=24)
    i = int(np.argmin(costs))
    return float(costs[i]), *positions[i]


def _find_layout(arr, obs, xs, ys, fonts, kernel, sigma, chars, size, count, x, baseline, advance, backend, bg):
    """Search a reduced alphabet before allocating a full bank for the best layout."""
    ink = np.abs(arr - bg)
    yy, xx = np.where(ink > max(8., 0.22 * float(np.percentile(ink, 99.5))))
    if not len(xx):
        raise ValueError("No visible ink for CJK blur calibration")
    width, height = int(np.ptp(xx)) + 1, int(np.ptp(yy)) + 1
    est = max(10, round((height - 1.6 * sigma) / 0.93))
    sizes = [size] if size is not None else range(max(9, est - 4), min(96, est + 4) + 1)
    common = set(chars)
    sample = "".join(ch for ch in _load_top_cjk_chars(1500) if ch in common)[:320]
    if len(sample) < 32:
        sample = chars[:320]
    layouts = []
    for fp in fonts:
        for sz in sizes:
            adv = float(advance or sz)
            n = int(count or max(1, round((width - 1.5 * sigma) / adv)))
            # Anchor at the middle of the visible ink so errors in the
            # estimated advance do not accumulate toward the right edge.
            x0 = round((int(xx.min()) + int(xx.max()) + 1 - (n - 1) * adv - sz) * 0.5)
            y0 = round((int(yy.min()) + int(yy.max()) + 1) * 0.5 + 0.37 * sz)
            offsets = [round(x)] if x is not None else range(x0 - 4, x0 + 5, 2)
            bases = [round(baseline)] if baseline is not None else range(y0 - 4, y0 + 5, 2)
            positions = [(a, b) for a in offsets for b in bases]
            if len(positions) == len(fonts) == len(sizes) == 1:
                return fp, sz, n, adv, *positions[0]
            bank = render_sprite_bank(fp, sz, sample, backend=backend, blur_kernel=kernel)
            cost, a, b = _layout_scores(obs, xs, ys, bank, adv, positions, n, len(kernel))
            layouts.append((cost, fp, sz, n, adv, a, b))
    if not layouts:
        raise ValueError("No CJK blur layout fits the image")
    layouts.sort(key=lambda t: t[0])
    if len(layouts) == 1:
        return layouts[0][1:]
    # The small alphabet may not contain the actual characters. Recheck
    # close layouts with more glyphs and one-pixel offsets before committing.
    shortlist = "".join(ch for ch in _load_top_cjk_chars(1500) if ch in common) or chars[:1500]
    best = layouts[0]
    # Extra faces can crowd out all sizes of the primary face. Preserve
    # its best competing layout if the early alphabet could not separate it.
    finalists = layouts[:3]
    if not any(item[1] == fonts[0] for item in finalists):
        primary = next((item for item in layouts if item[1] == fonts[0]), None)
        if primary is not None:
            finalists.append(primary)
    for i, (cost, fp, sz, n, adv, a, b) in enumerate(finalists):
        if cost > 1.5 * layouts[0][0] + 0.001:
            break
        bank = render_sprite_bank(fp, sz, shortlist, backend=backend, blur_kernel=kernel)
        positions = [(a + dx, b + dy) for dx in ((-1, 0, 1) if x is None else (0,))
                     for dy in ((-1, 0, 1) if baseline is None else (0,))]
        score, px, py = _layout_scores(obs, xs, ys, bank, adv, positions, n, len(kernel))
        if not i or score < best[0]:
            best = score, fp, sz, n, adv, px, py
    return best[1:]


def _glass_evidence(clean, raw, spec):
    """Approximate the displacement likelihood with its first two moments.

    Near a stroke the expected scatter variance is much higher than in
    the background. Compare independent frames without smoothing this cue.
    """
    smooth = blur_expectation(clean, spec, before_scatter=True) - float(spec.bg)
    radius = spec.scatter_radius
    mean = repeated_box_blur(smooth, radius, 1)
    second = repeated_box_blur(smooth ** 2, radius, 1)
    var = np.maximum(0., second - mean ** 2) + max(3., spec.noise_std) ** 2
    error = sum((mean - (frame - float(spec.bg))) ** 2 for frame in raw) / len(raw)
    return np.sum(np.log(var) + error / var, axis=(-2, -1), dtype=np.float64)


def _glass_neighbors(text, costs, chars, render, raw, spec, x, advance, uni, pairs, lm_weight):
    """Propose local substitutions, then verify the combined line as a whole."""
    result, combined = [], list(text)
    lookup = {ch: i for i, ch in enumerate(chars)}
    pad = math.ceil(3 * spec.sigma_x + spec.scatter_radius) + 2
    for i, row in enumerate(costs):
        # The sampled search can prune the only useful continuation of a
        # prefix. Reopen nearby glyphs in a bounded full-resolution window.
        prior = uni.copy()
        if lm_weight:
            left = lookup[text[i - 1]] if i else -1
            right = lookup[text[i + 1]] if i + 1 < len(text) else -1
            prior += np.array([pairs.get((left, j), 0.) + pairs.get((j, right), 0.) for j in range(len(chars))])
        ids = list(dict.fromkeys([lookup[text[i]], *np.argsort(row, kind="stable")[:20],
                                  *np.argsort(row - .003 * lm_weight * prior, kind="stable")[:16]]))
        choices = [text[:i] + chars[j] + text[i + 1:] for j in ids]
        lo = max(0, round(x + i * advance) - pad)
        hi = min(raw[0].shape[1], round(x + (i + 1) * advance) + pad)
        if hi <= lo or len(choices) == 1:
            continue
        clean = np.stack([render(t)[:, lo:hi] for t in choices])
        scores = _glass_evidence(clean, [frame[:, lo:hi] for frame in raw], spec)
        best = int(np.argmin(scores - 2. * lm_weight * prior[ids] / len(raw)))
        if best:
            result.append(choices[best])
            combined[i] = choices[best][i]
    return result + ["".join(combined)]


def solve_cjk_blur_line(
    target: np.ndarray, *, font_path: Path, size: int | None = None, sigma: float | None = None,
    count: int | None = None, x: float | None = None, baseline: float | None = None,
    advance: float | None = None, fg: int | None = None, bg: int | None = None,
    alphabet_name: str = "common", extra_chars: str = "", lm_weight: float = 0.15,
    prefix: str = "", suffix: str = "", beam_width: int = 16, top_k: int = 32,
    margin: float = 0.0, min_gap: float = 0.5, backend: str = "freetype",
    spec: DegradationSpec | None = None, frames: list[np.ndarray] | None = None,
    search_fonts: bool = False, font_paths: list[Path] | None = None,
    phys_gate: float | None = None, rescorer: SentenceRescorer | None = None,
) -> RegionResult:
    """Jointly decode overlapping glyphs and verify candidates on the original pixels."""
    raw = [to_luma(frame) for frame in frames] if frames else [to_luma(target)]
    h, w = raw[0].shape
    if spec is None:
        from unmosaic.detect import probe_region_degradation
        detected = probe_region_degradation(raw[0])
        est_sigma = sigma if sigma is not None else detected.sigma_x or 2.5
        spec = DegradationSpec(kind="gaussian_blur", sigma_x=est_sigma, sigma_y=est_sigma,
                               fg=detected.fg if fg is None else fg, bg=detected.bg if bg is None else bg)
    filtered, kernel, effective = prepare_blur(raw, spec)
    chars = "".join(dict.fromkeys(extra_chars)) if alphabet_name == "custom" else get_alphabet(alphabet_name, extra=extra_chars)
    if not chars:
        raise ValueError("No renderable characters in alphabet")
    step = max(2, min(4, round(effective)))
    xs, ys = np.arange(0, w, step, dtype=np.int32), np.arange(0, h, step, dtype=np.int32)
    contrast = float(spec.bg - spec.fg) or 1.
    obs = np.clip((spec.bg - np.stack(filtered)[:, ::step, ::step]) / contrast, 0, 1)
    fonts = font_paths or (list(dict.fromkeys([font_path, *_cjk_point_fonts(None)])) if search_fonts else [font_path])
    fp, sz, n, adv, x0, br = _find_layout(
        np.mean(filtered, axis=0), obs, xs, ys, fonts, kernel, effective, chars, size, count,
        x, baseline, advance, backend, spec.bg)
    bank = render_sprite_bank(fp, sz, chars, backend=backend, blur_kernel=kernel)
    sp, _, _, _, _, by, xp = bank
    if x is None or baseline is None:
        positions = [(x0 + dx, br + dy) for dx in (range(-2, 3) if x is None else (0,))
                     for dy in (range(-2, 3) if baseline is None else (0,))]
        _, x0, br = _layout_scores(obs, xs, ys, bank, adv, positions, n, len(kernel))
    _, uni, pairs = _cjk_priors(chars)
    language = "en" if chars.isascii() else "zh"

    def decode(gain):
        paths, physical, _, audit_slots = _decode_cjk_box_mean_final(
            obs, xs, ys, sp, None, by, xp, adv, -x0, br, n, chars, uni, pairs,
            model=MODEL_EXACT, sigma_obs=0.04, sigma_pos=0.0, eff_lm_w=lm_weight * 2 * 0.005 ** 2,
            uni_bias=0.5, box_mean_w=len(kernel), k_slot=80, top_k=max(8, top_k, beam_width),
            fit=MeanFit(gain) if gain != 1 else None)
        return list(dict.fromkeys([s for _, s in paths] + [physical])), audit_slots

    def render(text):
        return render_line(prefix + text + suffix, fp, size=sz, width=w, height=h,
                           x=x0 - len(prefix) * adv, baseline=br, advance=adv,
                           fg=spec.fg, bg=spec.bg, backend=backend)

    texts, audit_slots = decode(1.)
    # An ink estimate from the darkest blurred pixel is biased by stroke
    # width. Regress one contrast across the entire provisional sentence.
    target_ink = spec.bg - np.mean(raw, axis=0)
    initial = spec.bg - blur_expectation(render(texts[0]), spec)
    gain = float(np.clip(np.sum(target_ink * initial) / max(1., float(np.sum(initial ** 2))), 0.75, 1.0))
    if gain < 0.97 and fg is None:
        alternatives, audit_slots = decode(gain)
        texts = list(dict.fromkeys(texts + alternatives))
        spec = replace(spec, fg=int(round(spec.bg - contrast * gain)))
        contrast = float(spec.bg - spec.fg)
    use_moments = (spec.kind == "frosted_glass" and spec.scatter_radius >= 3 and n <= 16)
    if use_moments:
        extra = _glass_neighbors(texts[0], audit_slots(texts[0]), chars, render, raw, spec, x0, adv,
                                 uni, pairs, lm_weight)
        texts = list(dict.fromkeys(texts + extra))
    clean = np.stack([render(s) for s in texts])
    predictions = blur_expectation(clean, spec)
    # Average per-frame SSE. Never compare a candidate against one random draw.
    losses = sum(np.mean((predictions - frame) ** 2, axis=(1, 2), dtype=np.float64) for frame in raw) / len(raw)
    physical = texts[int(losses.argmin())]
    sigma_obs = max(0.008, math.sqrt(float(losses.min())) / abs(contrast))
    # The gate compares mean squared errors. Count independent samples at
    # the search resolution, including the frames averaged for glass.
    n_effective = len(raw) * len(xs) * len(ys)
    inputs = [dict(text=s, phys_cost=float(losses[i]) * n_effective / contrast ** 2,
                   alpha_rmse=math.sqrt(float(losses[i])) / abs(contrast)) for i, s in enumerate(texts)]
    notes = [f"font={fp.name}", f"size={sz}", f"x={x0}", f"baseline={br}", f"effective_sigma={effective:.3f}",
             f"sub={step}", f"alphabet={len(chars)}", f"frames={len(raw)}"]
    if use_moments and len(texts) > 1:
        # The raw RMSE still determines eligibility. Model the varying noise
        # of scattered pixels in the posterior, in units of normalized MSE.
        evidence = _glass_evidence(clean, raw, spec)
        for item, delta in zip(inputs, evidence - evidence.min()):
            item["observation_mse"] = float(delta) * sigma_obs ** 2 / (h * w)
        notes.append("glass_moment_audit=true")
    ranked, _, _ = rescore_with_physical_gate(
        inputs, model=MODEL_EXACT, n_active_blocks=n_effective, lm_weight=lm_weight,
        rescorer=rescorer or build_rescorer(lm_weight=lm_weight), lang=language, notes=notes,
        phys_gate=0.005 if phys_gate is None else phys_gate, posterior_sigma=sigma_obs)
    best = ranked[0]["text"]
    pred = predictions[texts.index(best)]
    slots = audit_slots(best)
    # Filtered glass uses one mean frame. Scale its noise accordingly.
    slot_sigma = sigma_obs * math.sqrt(len(filtered) / len(raw))
    positions, honest = _merge_cjk_slot_and_seq_positions(
        best, physical, ranked, slots, chars, MODEL_EXACT, sigma_obs, posterior_sigma=slot_sigma)
    if margin > 0 or min_gap > 0:
        for pos, costs in zip(positions, slots):
            first, second = np.sort(costs)[:2] if len(costs) > 1 else (0., math.inf)
            gap = (math.sqrt(second) - math.sqrt(first)) * abs(contrast) / math.sqrt(obs.size)
            if gap <= max(margin, min_gap):
                pos.is_uncertain, pos.display_char = True, "□"
        honest = "".join(p.display_char for p in positions)
    engine = "unmosaic.fixed_blur" if language == "en" else "unmosaic.cjk_blur"
    candidates = [CandidateResult(text=c["text"], score=round(c["alpha_rmse"] * abs(contrast), 4),
                                  engine=engine) for c in ranked[:8]]
    metrics = score_residual(np.broadcast_to(pred, (len(raw), h, w)), np.stack(raw))
    fit_pred = prepare_blur([pred], spec)[0][0] if spec.kind == "frosted_glass" else pred
    search_rmse = float(np.sqrt(np.mean((np.mean(filtered, axis=0) - fit_pred) ** 2)))
    return RegionResult(
        region_id=1, box=RegionBox(x=0, y=0, w=w, h=h), spec=spec, engine=engine, best_text=best,
        phys_only_text=physical, honest_text=honest, metrics=metrics, positions=positions,
        candidates=candidates, variants=get_variants(best), notes=notes,
        raw_engine_meta={"search_rmse": search_rmse, "font_path": str(fp), "size": sz, "x": x0, "baseline": br,
                         "advance": adv, "n_chars": n},
    )
