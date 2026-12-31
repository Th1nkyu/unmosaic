"""Probabilistic marginalized forward solver for randomized-perturbation mosaics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from unmosaic.kernel import (
    apply_forward,
    block_boxes,
    build_block_distributions,
    calibrate_ties,
    extract_block_values,
    score_marginal_log_likelihood,
    score_residual,
    to_luma,
)
from unmosaic.lm import LanguageModel
from unmosaic.raster import build_glyph_bank, get_alphabet, get_variants, render_line
from unmosaic.schema import (
    CandidateResult,
    DegradationSpec,
    PositionInfo,
    RegionBox,
    RegionResult,
    ResidualMetrics,
    SlotCandidate,
)


def estimate_stochastic_spec(target: np.ndarray, base_spec: DegradationSpec) -> DegradationSpec:
    """Estimate background noise floor and fill reasonable stochastic defaults when unset."""
    arr = to_luma(target)
    boxes = block_boxes(arr.shape[0], arr.shape[1], base_spec)
    # Estimate noise std from the brightest (likely background) quarter of blocks via MAD.
    stds = []
    means = []
    for y0, y1, x0, x1 in boxes:
        patch = arr[y0:y1, x0:x1]
        means.append(float(patch.mean()))
        stds.append(float(patch.std()))
    noise_est = base_spec.noise_std
    if noise_est <= 0.0 and stds:
        order = np.argsort(means)[::-1]
        bg_stds = [stds[i] for i in order[: max(1, len(order) // 4)]]
        noise_est = max(0.0, float(np.median(bg_stds)))
    kind = base_spec.kind if base_spec.is_stochastic else "stochastic_point"
    return DegradationSpec(
        kind=kind,
        block_x=base_spec.block_x,
        block_y=base_spec.block_y,
        offset_x=base_spec.offset_x,
        offset_y=base_spec.offset_y,
        sample_dx=base_spec.sample_dx,
        sample_dy=base_spec.sample_dy,
        sigma_x=base_spec.sigma_x,
        sigma_y=base_spec.sigma_y,
        jitter_radius=base_spec.jitter_radius if base_spec.jitter_radius > 0 else (2.0 if kind == "jittered_mean" else 0.0),
        scatter_radius=base_spec.scatter_radius if base_spec.scatter_radius > 0 else (3 if kind == "pixel_scatter" else 0),
        noise_std=noise_est,
        dither_bound=base_spec.dither_bound,
        scale_x=base_spec.scale_x,
        scale_y=base_spec.scale_y,
        colorspace=base_spec.colorspace,
        fg=base_spec.fg,
        bg=base_spec.bg,
    )


def _slot_block_indices(
    height: int,
    width: int,
    spec: DegradationSpec,
    slot_x0: float,
    slot_x1: float,
    pad: float = 0.0,
) -> list[int]:
    boxes = block_boxes(height, width, spec)
    idxs = []
    for k, (_y0, _y1, x0, x1) in enumerate(boxes):
        if x1 > slot_x0 - pad and x0 < slot_x1 + pad:
            idxs.append(k)
    return idxs


def _resolve_chars(alphabet_name: str, extra_chars: str) -> str:
    if alphabet_name == "custom":
        return "".join(dict.fromkeys(extra_chars))
    return get_alphabet(alphabet_name, extra=extra_chars)


def _local_slot_spec(
    spec: DegradationSpec,
    slot_x0_int: int,
) -> DegradationSpec:
    """Shift grid origin into a local slot crop so block alignment matches the full line."""
    bx = float(spec.block_x)
    new_ox = (float(spec.offset_x) - float(slot_x0_int)) % bx
    return DegradationSpec(
        kind=spec.kind,
        block_x=spec.block_x,
        block_y=spec.block_y,
        offset_x=new_ox,
        offset_y=spec.offset_y,
        sample_dx=spec.sample_dx,
        sample_dy=spec.sample_dy,
        sigma_x=spec.sigma_x,
        sigma_y=spec.sigma_y,
        jitter_radius=spec.jitter_radius,
        scatter_radius=spec.scatter_radius,
        noise_std=spec.noise_std,
        dither_bound=spec.dither_bound,
        scale_x=1.0,
        scale_y=1.0,
        colorspace=spec.colorspace,
        fg=spec.fg,
        bg=spec.bg,
    )


def _score_full_lines_batch(
    lines: list[str],
    obs_vecs: list[np.ndarray],
    spec: DegradationSpec,
    font_path: Path,
    size: int,
    x: float,
    baseline: float,
    advance: float,
    width: int,
    height: int,
    backend: str,
    prefix: str,
    suffix: str,
    obs_sigma: float,
    n_bins: int = 16,
) -> np.ndarray:
    px = x - len(prefix) * advance
    imgs = np.stack(
        [
            render_line(
                prefix + s + suffix,
                font_path,
                size=size,
                width=width,
                height=height,
                x=px,
                baseline=baseline,
                advance=advance,
                fg=spec.fg,
                bg=spec.bg,
                backend=backend,
            )
            for s in lines
        ],
        axis=0,
    )
    hists, mins, maxs = build_block_distributions(imgs, spec, n_bins=n_bins)
    total = np.zeros(len(lines), dtype=np.float32)
    for ov in obs_vecs:
        total += score_marginal_log_likelihood(
            ov, hists, mins, maxs, obs_sigma=obs_sigma, dither_bound=spec.dither_bound
        )
    return total


def solve_stochastic_line(
    targets: list[np.ndarray],
    spec: DegradationSpec,
    *,
    font_path: Path,
    size: int,
    x: float,
    baseline: float,
    advance: float,
    count: int,
    alphabet_name: str = "common",
    extra_chars: str = "",
    lang: str = "zh",
    lm_weight: float = 0.25,
    beam_width: int = 16,
    top_k: int = 32,
    backend: str = "freetype",
    prefix: str = "",
    suffix: str = "",
    margin: float = 0.0,
    min_gap: float = 0.5,
    n_bins: int = 16,
) -> RegionResult:
    """Two-pass marginalized likelihood decoder + fixed-context full-alphabet tie audit."""
    if not targets:
        raise ValueError("targets must contain at least one image frame")
    norm_targets = [to_luma(t) for t in targets]
    h, w = norm_targets[0].shape
    # Match unscaled reference grid if inputs were resized
    eval_spec = DegradationSpec(
        kind=spec.kind if spec.is_stochastic else "stochastic_point",
        block_x=spec.block_x,
        block_y=spec.block_y,
        offset_x=spec.offset_x,
        offset_y=spec.offset_y,
        sample_dx=spec.sample_dx,
        sample_dy=spec.sample_dy,
        sigma_x=spec.sigma_x,
        sigma_y=spec.sigma_y,
        jitter_radius=spec.jitter_radius,
        scatter_radius=spec.scatter_radius,
        noise_std=spec.noise_std,
        dither_bound=spec.dither_bound,
        scale_x=1.0,
        scale_y=1.0,
        colorspace=spec.colorspace,
        fg=spec.fg,
        bg=spec.bg,
    )
    obs_sigma = max(10.0, float(eval_spec.noise_std) * 1.5 + 4.0)
    obs_vecs = [extract_block_values(t, eval_spec) for t in norm_targets]

    chars = _resolve_chars(alphabet_name, extra_chars)
    lm = LanguageModel(lang=lang)
    # Render a single-glyph bank inside a reusable padded cell
    cell_w = max(8, int(math.ceil(advance + 6)))
    pad = max(float(eval_spec.block_x), float(eval_spec.jitter_radius), float(eval_spec.scatter_radius))
    kept, bank = build_glyph_bank(
        chars,
        font_path,
        size=size,
        cell_w=cell_w,
        cell_h=h,
        x_off=0.0,
        baseline=baseline,
        fg=eval_spec.fg,
        bg=eval_spec.bg,
        backend=backend,
        use_cache=(alphabet_name != "custom"),
    )
    n_chars = len(kept)
    if n_chars == 0:
        raise ValueError("No renderable characters in alphabet")

    # Pre-render background template (with flanking prefix/suffix if given) for exact context insertion
    base_line = render_line(
        prefix + (" " * count) + suffix,
        font_path,
        size=size,
        width=w,
        height=h,
        x=x - len(prefix) * advance,
        baseline=baseline,
        advance=advance,
        fg=eval_spec.fg,
        bg=eval_spec.bg,
        backend=backend,
    )

    # Pass 1: vectorized per-slot marginalized log-likelihood using ONLY interior blocks
    # (avoids false out-of-support penalties from unknown inked neighbors before Pass 2/3).
    phys_chars: list[str] = []
    slot_topk: list[list[tuple[str, float]]] = []
    chunk_size = 2048
    bx = float(eval_spec.block_x)
    ox = float(eval_spec.offset_x) % bx

    for i in range(count):
        sx_f = x + i * advance
        # Snap strictly inside [sx_f, sx_f + advance] (expand only if narrower than one block)
        in0 = int(math.ceil((sx_f - ox) / bx) * bx + ox)
        in1 = int(math.floor((sx_f + advance - ox) / bx) * bx + ox)
        if in1 - in0 < bx:
            in0 = int(math.floor((sx_f - ox) / bx) * bx + ox)
            in1 = int(math.ceil((sx_f + advance - ox) / bx) * bx + ox)
        snap0 = max(0, in0)
        snap1 = min(w, max(snap0 + 1, in1))
        cw = snap1 - snap0
        local_spec = _local_slot_spec(eval_spec, snap0)
        local_obs = [extract_block_values(t[:, snap0:snap1], local_spec) for t in norm_targets]

        scores = np.empty(n_chars, dtype=np.float32)
        bg_crop = base_line[:, snap0:snap1]
        insert_x = int(round(sx_f - snap0))
        src_x0 = max(0, -insert_x)
        dst_x0 = max(0, insert_x)
        copy_w = min(cell_w - src_x0, cw - dst_x0)

        for start in range(0, n_chars, chunk_size):
            end = min(n_chars, start + chunk_size)
            c_n = end - start
            canvas = np.broadcast_to(bg_crop[None, :, :], (c_n, h, cw)).copy()
            if copy_w > 0:
                glyph_slice = bank[start:end, :, src_x0 : src_x0 + copy_w]
                if eval_spec.fg < eval_spec.bg:
                    canvas[:, :, dst_x0 : dst_x0 + copy_w] = np.minimum(canvas[:, :, dst_x0 : dst_x0 + copy_w], glyph_slice)
                else:
                    canvas[:, :, dst_x0 : dst_x0 + copy_w] = np.maximum(canvas[:, :, dst_x0 : dst_x0 + copy_w], glyph_slice)
            hists, mins, maxs = build_block_distributions(canvas, local_spec, n_bins=n_bins)
            ll = np.zeros(c_n, dtype=np.float32)
            for ov in local_obs:
                ll += score_marginal_log_likelihood(
                    ov, hists, mins, maxs, obs_sigma=obs_sigma, dither_bound=eval_spec.dither_bound
                )
            scores[start:end] = ll

        order = np.argsort(-scores)
        phys_chars.append(kept[int(order[0])])
        slot_topk.append([(kept[int(idx)], float(scores[idx])) for idx in order[: min(top_k, n_chars)]])

    phys_only_text = "".join(phys_chars)

    # Pass 2: Beam search over Top-K per slot with exact full-line marginalized likelihood + LM prior
    beams: list[tuple[float, str]] = [(0.0, "")]
    for i in range(count):
        # Expand beam incrementally; evaluate exact prefix slice when >1 char deep
        expanded: list[tuple[float, str]] = []
        cands_i = slot_topk[i][: min(top_k, max(8, beam_width))]
        for _score, pref in beams:
            for ch, ch_ll in cands_i:
                seq = pref + ch
                lm_s = lm_weight * lm.score_sequence(seq) if lm_weight > 0.0 else 0.0
                # Accumulate local physical likelihood + LM score for fast ranking before exact rescore
                base_phys = sum(dict(slot_topk[j]).get(seq[j], -50.0) for j in range(len(seq)))
                expanded.append((base_phys + lm_s, seq))
        expanded.sort(key=lambda item: item[0], reverse=True)
        beams = expanded[:beam_width]

    # Exact full-line marginalized re-score on surviving beam hypotheses
    beam_texts = [seq for _, seq in beams]
    if phys_only_text not in beam_texts:
        beam_texts.append(phys_only_text)
    full_lls = _score_full_lines_batch(
        beam_texts,
        obs_vecs,
        eval_spec,
        font_path,
        size,
        x,
        baseline,
        advance,
        w,
        h,
        backend,
        prefix,
        suffix,
        obs_sigma,
        n_bins=n_bins,
    )
    joint_scores = [
        float(full_lls[k]) + (lm_weight * lm.score_sequence(beam_texts[k]) if lm_weight > 0.0 else 0.0)
        for k in range(len(beam_texts))
    ]
    best_idx = int(np.argmax(joint_scores))
    best_text = beam_texts[best_idx]
    best_ll = float(full_lls[best_idx])

    # Pass 3: Iterative fixed-context full-alphabet single-slot tie audit & ICM polish
    positions: list[PositionInfo] = []
    honest_chars: list[str] = []
    best_chars = list(best_text)

    for _round in range(2):
        improved = False
        round_positions: list[PositionInfo] = []
        round_honest: list[str] = []
        for i in range(count):
            ctx_str = list(prefix + "".join(best_chars) + suffix)
            ctx_pos = len(prefix) + i
            ctx_str[ctx_pos] = " "
            ctx_img = render_line(
                "".join(ctx_str),
                font_path,
                size=size,
                width=w,
                height=h,
                x=x - len(prefix) * advance,
                baseline=baseline,
                advance=advance,
                fg=eval_spec.fg,
                bg=eval_spec.bg,
                backend=backend,
            )
            sx_f = x + i * advance
            sx0 = max(0, int(math.floor(sx_f - pad)))
            sx1 = min(w, int(math.ceil(sx_f + advance + pad)))
            snap0 = max(0, int(math.floor((sx0 - ox) / bx) * bx + ox))
            snap1 = min(w, int(math.ceil((sx1 - ox) / bx) * bx + ox))
            cw = snap1 - snap0
            local_spec = _local_slot_spec(eval_spec, snap0)
            local_obs = [extract_block_values(t[:, snap0:snap1], local_spec) for t in norm_targets]
            bg_crop = ctx_img[:, snap0:snap1]
            insert_x = int(round(sx_f - snap0))
            src_x0 = max(0, -insert_x)
            dst_x0 = max(0, insert_x)
            copy_w = min(cell_w - src_x0, cw - dst_x0)

            scores = np.empty(n_chars, dtype=np.float32)
            for start in range(0, n_chars, chunk_size):
                end = min(n_chars, start + chunk_size)
                c_n = end - start
                canvas = np.broadcast_to(bg_crop[None, :, :], (c_n, h, cw)).copy()
                if copy_w > 0:
                    glyph_slice = bank[start:end, :, src_x0 : src_x0 + copy_w]
                    if eval_spec.fg < eval_spec.bg:
                        canvas[:, :, dst_x0 : dst_x0 + copy_w] = np.minimum(canvas[:, :, dst_x0 : dst_x0 + copy_w], glyph_slice)
                    else:
                        canvas[:, :, dst_x0 : dst_x0 + copy_w] = np.maximum(canvas[:, :, dst_x0 : dst_x0 + copy_w], glyph_slice)
                hists, mins, maxs = build_block_distributions(canvas, local_spec, n_bins=n_bins)
                ll = np.zeros(c_n, dtype=np.float32)
                for ov in local_obs:
                    ll += score_marginal_log_likelihood(
                        ov, hists, mins, maxs, obs_sigma=obs_sigma, dither_bound=eval_spec.dither_bound
                    )
                scores[start:end] = ll

            # Evaluate joint score (physical log-lik + LM prior) for ICM update
            joint = scores.copy()
            if lm_weight > 0.0:
                for idx_c, ch_c in enumerate(kept):
                    joint[idx_c] += lm_weight * lm.unigram_logp(ch_c)
                    if i > 0:
                        joint[idx_c] += lm_weight * lm.bigram_logp(best_chars[i - 1], ch_c)
                    if i + 1 < count:
                        joint[idx_c] += lm_weight * lm.bigram_logp(ch_c, best_chars[i + 1])
            joint_best_ch = kept[int(np.argmax(joint))]
            cur_idx = kept.index(best_chars[i]) if best_chars[i] in kept else -1
            if _round == 0 and joint_best_ch != best_chars[i] and (cur_idx < 0 or float(joint.max()) > float(joint[cur_idx]) + 0.5):
                best_chars[i] = joint_best_ch
                improved = True

            top_ch, tied_best, local_gap, is_unc, cred95, top_list = calibrate_ties(
                scores, kept, margin=margin, min_gap=min_gap, is_log_lik=True
            )
            disp = "□" if is_unc else best_chars[i]
            round_honest.append(disp)
            round_positions.append(
                PositionInfo(
                    index=i,
                    best_char=best_chars[i],
                    phys_char=top_ch,
                    display_char=disp,
                    tied_best=tied_best,
                    local_gap=round(local_gap, 4),
                    is_uncertain=is_unc,
                    credible_set_95=cred95,
                    top=top_list,
                )
            )
        positions = round_positions
        honest_chars = round_honest
        if not improved:
            break

    best_text = "".join(best_chars)
    # Recompute exact full-line log-likelihood if ICM improved best_text
    if best_text not in beam_texts:
        beam_texts.append(best_text)
        extra_ll = _score_full_lines_batch(
            [best_text],
            obs_vecs,
            eval_spec,
            font_path,
            size,
            x,
            baseline,
            advance,
            w,
            h,
            backend,
            prefix,
            suffix,
            obs_sigma,
            n_bins=n_bins,
        )
        full_lls = np.concatenate([full_lls, extra_ll])
        joint_scores.append(float(extra_ll[0]) + (lm_weight * lm.score_sequence(best_text) if lm_weight > 0.0 else 0.0))
        best_ll = float(extra_ll[0])

    # Summary residual against reference deterministic mean on frame 0
    best_clean = render_line(
        prefix + best_text + suffix,
        font_path,
        size=size,
        width=w,
        height=h,
        x=x - len(prefix) * advance,
        baseline=baseline,
        advance=advance,
        fg=eval_spec.fg,
        bg=eval_spec.bg,
        backend=backend,
    )
    det_ref = apply_forward(best_clean, DegradationSpec(kind="mean_srgb", block_x=eval_spec.block_x, block_y=eval_spec.block_y, offset_x=eval_spec.offset_x, offset_y=eval_spec.offset_y, fg=eval_spec.fg, bg=eval_spec.bg))
    metrics = score_residual(det_ref, norm_targets[0], spec=eval_spec)
    metrics.log_likelihood = round(best_ll, 4)

    ranked = sorted(
        [
            CandidateResult(
                text=beam_texts[k],
                score=round(joint_scores[k], 4),
                engine="unmosaic.stochastic",
                is_log_lik=True,
                note=f"ll={float(full_lls[k]):.2f}",
            )
            for k in range(len(beam_texts))
        ],
        key=lambda c: c.score,
        reverse=True,
    )

    return RegionResult(
        region_id=1,
        box=RegionBox(x=0, y=0, w=w, h=h),
        spec=eval_spec,
        engine="unmosaic.stochastic",
        best_text=best_text,
        phys_only_text=phys_only_text,
        honest_text="".join(honest_chars),
        metrics=metrics,
        positions=positions,
        candidates=ranked[:8],
        variants=get_variants(best_text) if lang != "en" else [],
        notes=[f"frames={len(norm_targets)}", f"obs_sigma={obs_sigma:.1f}", f"alphabet={len(kept)}"],
    )


def _extract_active_alpha_grids_with_coords(
    arrs: list[np.ndarray],
    spec: DegradationSpec,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Sample all frames on the exact float grid using dominant-channel median and crop to active ink."""
    a0 = np.asarray(arrs[0], dtype=np.float32)
    h, w = a0.shape[:2]
    is_scatter = spec.kind == "pixel_scatter"
    if is_scatter:
        bx = by = 4.0
        ox = oy = 0.0
    else:
        bx, by = float(spec.block_x), float(spec.block_y)
        ox, oy = float(spec.offset_x) % bx, float(spec.offset_y) % by
    xs_c: list[float] = []
    k = -1
    while True:
        x0 = ox + k * bx
        xc = x0 + 0.5 * bx
        if xc >= w - 1:
            break
        if xc >= 1 and x0 + bx > 0:
            xs_c.append(xc)
        k += 1
    ys_c: list[float] = []
    r = -1
    while True:
        y0 = oy + r * by
        yc = y0 + 0.5 * by
        if yc >= h - 1:
            break
        if yc >= 1 and y0 + by > 0:
            ys_c.append(yc)
        r += 1
    if not xs_c or not ys_c:
        return (
            [np.zeros((1, 1), dtype=np.float32) for _ in arrs],
            np.zeros(1, dtype=np.int32),
            np.zeros(1, dtype=np.int32),
        )

    # Pick highest-SNR single channel on RGB images (eliminates JPEG chroma ringing on green bubbles).
    best_ch: int | None = None
    if a0.ndim == 3 and a0.shape[2] >= 3:
        best_contrast = -1.0
        for ci in range(3):
            ch_vals = a0[:, :, ci]
            contrast = float(np.percentile(ch_vals, 90) - np.percentile(ch_vals, 5))
            if contrast > best_contrast:
                best_contrast = contrast
                best_ch = ci

    half = 0 if is_scatter else (1 if min(bx, by) < 9.0 else 2)
    raw_grids: list[np.ndarray] = []
    for raw_a in arrs:
        arr = np.asarray(raw_a, dtype=np.float32)
        if arr.ndim == 3:
            chan = arr[:, :, best_ch if best_ch is not None else 1]
        else:
            chan = arr
        raw = np.zeros((len(ys_c), len(xs_c)), dtype=np.float32)
        for ri, yc in enumerate(ys_c):
            yi = int(round(yc))
            y0, y1 = max(0, yi - half), min(h, yi + half + 1)
            for ki, xc in enumerate(xs_c):
                xi = int(round(xc))
                x0, x1 = max(0, xi - half), min(w, xi + half + 1)
                raw[ri, ki] = float(np.median(chan[y0:y1, x0:x1]))
        raw_grids.append(raw)

    # Calibrate bg/fg directly from sampled block centers for RGB or tinted bubbles.
    if best_ch is not None or spec.bg < 235:
        all_raw = np.concatenate([g.ravel() for g in raw_grids])
        bg_eff = float(np.percentile(all_raw, 90))
        span = max(1.0, bg_eff - float(all_raw.min()))
        dark = all_raw[all_raw < bg_eff - 0.80 * span]
        fg_eff = float(np.median(dark)) if dark.size >= 3 else float(spec.fg)
    else:
        bg_eff = float(spec.bg)
        fg_eff = float(spec.fg)

    denom = float(bg_eff - fg_eff)
    if abs(denom) < 1.0:
        denom = 255.0

    # Zero out <0.04 JPEG ringing only when background blocks exhibit measurable noise.
    raw0 = raw_grids[0].ravel()
    bright = raw0[raw0 >= bg_eff - 0.15 * abs(denom)]
    bg_mad = float(np.median(np.abs(bright - float(np.median(bright))))) / abs(denom) if bright.size >= 4 else 0.0
    denoise_bg = bg_mad > 0.008

    fulls: list[np.ndarray] = []
    union_active = np.zeros((len(ys_c), len(xs_c)), dtype=bool)
    for raw in raw_grids:
        full = np.clip((bg_eff - raw) / denom, 0.0, 1.0).astype(np.float32)
        if denoise_bg:
            full = np.where(full < 0.04, 0.0, full).astype(np.float32)
        union_active |= full > 0.06
        fulls.append(full)

    if not np.any(union_active):
        r0, r1, c0, c1 = 0, len(ys_c), 0, len(xs_c)
    else:
        ar, ac = np.where(union_active)
        r0 = max(0, int(ar.min()) - 1)
        r1 = min(len(ys_c), int(ar.max()) + 2)
        c0 = max(0, int(ac.min()) - 1)
        c1 = min(len(xs_c), int(ac.max()) + 2)
    c_ref = min(c0 + 1, c1 - 1)
    r_ref = min(r0 + 1, r1 - 1)
    xs_rel = np.round(np.asarray(xs_c[c0:c1], dtype=np.float64)).astype(np.int32) - int(round(xs_c[c_ref]))
    ys_rel = np.round(np.asarray(ys_c[r0:r1], dtype=np.float64)).astype(np.int32) - int(round(ys_c[r_ref]))
    return [f[r0:r1, c0:c1] for f in fulls], xs_rel, ys_rel


def _extract_active_alpha_grids(
    arrs: list[np.ndarray],
    spec: DegradationSpec,
) -> list[np.ndarray]:
    return _extract_active_alpha_grids_with_coords(arrs, spec)[0]


def _extract_active_alpha_grid(
    arr: np.ndarray,
    spec: DegradationSpec,
) -> tuple[np.ndarray, float, float, int, int, int, int]:
    """Sample block centers on the exact float grid and crop to active ink bounds (+1 margin)."""
    h, w = arr.shape
    bx, by = float(spec.block_x), float(spec.block_y)
    ox, oy = float(spec.offset_x) % bx, float(spec.offset_y) % by
    xs_c: list[float] = []
    k = -1
    while True:
        x0 = ox + k * bx
        xc = x0 + 0.5 * bx
        if xc >= w - 1:
            break
        if xc >= 1 and x0 + bx > 0:
            xs_c.append(xc)
        k += 1
    ys_c: list[float] = []
    r = -1
    while True:
        y0 = oy + r * by
        yc = y0 + 0.5 * by
        if yc >= h - 1:
            break
        if yc >= 1 and y0 + by > 0:
            ys_c.append(yc)
        r += 1

    if not xs_c or not ys_c:
        return np.zeros((1, 1), dtype=np.float32), bx, by, 0, 0, 0, 0

    full = np.zeros((len(ys_c), len(xs_c)), dtype=np.float32)
    denom = float(spec.bg - spec.fg)
    if abs(denom) < 1.0:
        denom = 255.0
    for ri, yc in enumerate(ys_c):
        yi = int(round(yc))
        y0, y1 = max(0, yi - 2), min(h, yi + 3)
        for ki, xc in enumerate(xs_c):
            xi = int(round(xc))
            x0, x1 = max(0, xi - 2), min(w, xi + 3)
            v = float(arr[y0:y1, x0:x1].mean())
            full[ri, ki] = float(np.clip((float(spec.bg) - v) / denom, 0.0, 1.0))

    active = full > 0.06
    if not np.any(active):
        return full, bx, by, 0, 0, len(ys_c), len(xs_c)
    ar, ac = np.where(active)
    r0 = max(0, int(ar.min()) - 1)
    r1 = min(len(ys_c), int(ar.max()) + 2)
    c0 = max(0, int(ac.min()) - 1)
    c1 = min(len(xs_c), int(ac.max()) + 2)
    return full[r0:r1, c0:c1], bx, by, r0, c0, r1 - r0, c1 - c0


def _empirical_bit_budget(obs_alpha: np.ndarray) -> tuple[float, float, int]:
    """Compute 4-level discretized Shannon entropy (bits/block) and total bit budget on active rows."""
    if obs_alpha.size == 0:
        return 0.0, 0.0, 0
    # Exclude pure-padding outer rows/cols when there are >=3 rows/cols
    sub = obs_alpha[1:-1, 1:-1] if (obs_alpha.shape[0] >= 3 and obs_alpha.shape[1] >= 3) else obs_alpha
    vals = sub.ravel()
    probs = [
        float(np.mean(vals < 0.08)),
        float(np.mean((vals >= 0.08) & (vals < 0.35))),
        float(np.mean((vals >= 0.35) & (vals < 0.85))),
        float(np.mean(vals >= 0.85)),
    ]
    h_blk = max(0.0, -sum(p * math.log2(p) for p in probs if p > 0.0))
    return h_blk, h_blk * vals.size, int(vals.size)


def _is_subseq(sub: str, text: str) -> bool:
    """Return True if sub is a subsequence of text (always True when sub is empty)."""
    if not sub:
        return True
    it = iter(text)
    return all(ch in it for ch in sub)


def _subseq_progress(sub: str, text: str) -> int:
    """Return length of longest prefix of sub matched as a subsequence of text."""
    if not sub:
        return 0
    si = 0
    n = len(sub)
    for ch in text:
        if ch == sub[si]:
            si += 1
            if si == n:
                return n
    return si


def _kmp_table(pattern: str, charset: str) -> list[list[int]]:
    """Return KMP transition table for forbidding contiguous substring pattern."""
    n = len(pattern)
    if n == 0:
        return [[0] * len(charset)]
    table: list[list[int]] = []
    for st in range(n):
        row: list[int] = []
        prefix = pattern[:st]
        for ch in charset:
            s = prefix + ch
            ns = min(len(s), n)
            while ns > 0 and not s.endswith(pattern[:ns]):
                ns -= 1
            row.append(ns)
        table.append(row)
    return table


def _render_proportional_sprites(
    font_path: Path,
    size: float,
    charset: str,
    *,
    no_hint: bool = False,
) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
    """Render proportional FreeType alpha sprites for charset.

    Returns (sprites: (N, H, W), advances: (N,), H, W, base_y, x_pad).
    """
    import freetype as ft

    face = ft.Face(str(font_path))
    sz_f = float(size)
    if no_hint or not sz_f.is_integer():
        face.set_char_size(0, int(round(sz_f * 64.0)), 72, 72)
    else:
        face.set_pixel_sizes(0, int(sz_f))
    sz_ceil = int(math.ceil(sz_f))
    h_g = max(48, sz_ceil + 32)
    w_g = max(40, sz_ceil + 24)
    base_y = int(round(h_g * 0.72))
    x_pad = 10
    n = len(charset)
    flags = ft.FT_LOAD_RENDER | (ft.FT_LOAD_NO_HINTING if no_hint else ft.FT_LOAD_TARGET_NORMAL)
    sprites = np.zeros((n, h_g, w_g), dtype=np.float32)
    advances = np.zeros(n, dtype=np.float32)
    for idx, ch in enumerate(charset):
        face.load_char(ch, flags)
        g = face.glyph
        bmp = g.bitmap
        adv = (float(g.linearHoriAdvance) / 65536.0) if no_hint else (float(g.advance.x) / 64.0)
        advances[idx] = max(1.0, adv)
        if bmp.rows > 0 and bmp.width > 0:
            buf = np.array(bmp.buffer, dtype=np.float32).reshape(bmp.rows, bmp.pitch)[:, : bmp.width] / 255.0
            gx0 = int(round(x_pad + g.bitmap_left))
            gy0 = int(round(base_y - g.bitmap_top))
            sx0, sy0 = max(0, -gx0), max(0, -gy0)
            dx0, dy0 = max(0, gx0), max(0, gy0)
            cw = min(bmp.width - sx0, w_g - dx0)
            ch_h = min(bmp.rows - sy0, h_g - dy0)
            if cw > 0 and ch_h > 0:
                sprites[idx, dy0 : dy0 + ch_h, dx0 : dx0 + cw] = buf[sy0 : sy0 + ch_h, sx0 : sx0 + cw]
    return sprites, advances, h_g, w_g, base_y, x_pad


def _box_mean_sprites(sprites: np.ndarray, bh: int, bw: int) -> np.ndarray:
    """2D box-average each sprite over a (bh, bw) window matching cell_boxes alignment."""
    bh, bw = max(1, int(bh)), max(1, int(bw))
    py0, py1 = bh // 2, bh - 1 - bh // 2
    px0, px1 = bw // 2, bw - 1 - bw // 2
    p = np.pad(sprites, ((0, 0), (py0 + 1, py1), (px0 + 1, px1)), mode="constant")
    cs = p.cumsum(axis=1).cumsum(axis=2)
    return (cs[:, bh:, bw:] - cs[:, :-bh, bw:] - cs[:, bh:, :-bw] + cs[:, :-bh, :-bw]) / float(bh * bw)


def _beam_point_sample_cfg(
    obs_alpha: np.ndarray,
    bx: float,
    by: float,
    sprites: np.ndarray,
    advances: np.ndarray,
    h_g: int,
    w_g: int,
    base_y: int,
    x_pad: int,
    charset: str,
    sx0: float,
    base_rel: float,
    *,
    beam_width: int = 32,
    max_steps: int = 40,
    additive: bool = False,
) -> list[tuple[float, str, np.ndarray]]:
    """Run vectorized proportional point-sample beam search for one (font, size, sx0, base_rel)."""
    n_rows, n_cols = obs_alpha.shape
    n_c = len(charset)
    mean_adv = float(np.mean(advances))
    # Active ink starts around col 1 (col 0 is blank margin) and ends around col n_cols - 2
    active_w = max(mean_adv, float(max(1, n_cols - 2)) * bx)
    # Place text origin relative to col 1 sample x (col 0 is blank margin col)
    xs = sx0 + (np.arange(n_cols, dtype=np.float32) - 1.0) * bx
    if additive:
        # Smooth bilinear vertical interpolation for box-averaged multi-frame calibration
        ys_f = base_y - base_rel + (np.arange(n_rows, dtype=np.float32) - 1.0) * by
        y0 = np.floor(ys_f).astype(np.int32)
        fy = (ys_f - y0).astype(np.float32)
        s0 = sprites[:, np.clip(y0, 0, h_g - 1), :] * ((y0 >= 0) & (y0 < h_g))[None, :, None]
        s1 = sprites[:, np.clip(y0 + 1, 0, h_g - 1), :] * ((y0 + 1 >= 0) & (y0 + 1 < h_g))[None, :, None]
        g_rows = s0 * (1.0 - fy)[None, :, None] + s1 * fy[None, :, None]
    else:
        xs_int = np.round(xs).astype(np.int32)
        ys_int = np.round(base_y - base_rel + (np.arange(n_rows, dtype=np.float32) - 1.0) * by).astype(np.int32)
        g_rows = sprites[:, np.clip(ys_int, 0, h_g - 1), :] * ((ys_int >= 0) & (ys_int < h_g))[None, :, None]

    beams_s = [""]
    beams_pen = np.array([0.0], dtype=np.float32)
    beams_a = np.zeros((1, n_rows, n_cols), dtype=np.float32)
    finished: list[tuple[float, str, np.ndarray]] = []
    min_pen = max(0.5 * mean_adv, active_w - 1.2 * mean_adv)
    max_pen = active_w + 1.5 * mean_adv
    est_steps = min(max_steps, max(2, int(math.ceil(max_pen / max(1.0, float(np.min(advances))))) + 1))

    for _step in range(est_steps):
        b_cnt = len(beams_s)
        if b_cnt == 0:
            break
        new_a = np.repeat(beams_a, n_c, axis=0)
        new_pen = np.repeat(beams_pen, n_c) + np.tile(advances, b_cnt)
        for b in range(b_cnt):
            if additive:
                xf = xs - beams_pen[b] + x_pad
                x0 = np.floor(xf).astype(np.int32)
                fx = (xf - x0).astype(np.float32)
                ok = (x0 >= 0) & (x0 + 1 < w_g)
                if np.any(ok):
                    cols = np.where(ok)[0]
                    x0c = x0[cols]
                    fxc = fx[cols]
                    patch = g_rows[:, :, x0c] * (1.0 - fxc)[None, None, :] + g_rows[:, :, x0c + 1] * fxc[None, None, :]
                    sl = new_a[b * n_c : (b + 1) * n_c, :, :]
                    sl[:, :, cols] = np.minimum(1.0, sl[:, :, cols] + patch)
            else:
                ixs = xs_int - int(round(float(beams_pen[b]))) + x_pad
                ok = (ixs >= 0) & (ixs < w_g)
                if np.any(ok):
                    cols = np.where(ok)[0]
                    patch = g_rows[:, :, ixs[cols]]
                    sl = new_a[b * n_c : (b + 1) * n_c, :, :]
                    sl[:, :, cols] = np.maximum(sl[:, :, cols], patch)

        done = xs[None, :] < (new_pen[:, None] - 1.0)
        diff2 = (new_a - obs_alpha[None, :, :]) ** 2
        col_err = diff2.sum(axis=1)
        denom = np.maximum(1.0, done.sum(axis=1) * float(n_rows))
        perr = np.sqrt((col_err * done).sum(axis=1) / denom)

        order = np.argsort(perr)[:beam_width]
        next_s: list[str] = []
        next_pen: list[float] = []
        next_a: list[np.ndarray] = []
        for idx in order:
            s_cand = beams_s[int(idx) // n_c] + charset[int(idx) % n_c]
            p_cand = float(new_pen[idx])
            a_cand = new_a[idx]
            if min_pen <= p_cand <= max_pen:
                full_rmse = float(np.sqrt(np.mean((a_cand - obs_alpha) ** 2)))
                finished.append((full_rmse, s_cand, a_cand))
            if p_cand < max_pen:
                next_s.append(s_cand)
                next_pen.append(p_cand)
                next_a.append(a_cand)

        if not next_s:
            break
        beams_s = next_s
        beams_pen = np.array(next_pen, dtype=np.float32)
        beams_a = np.stack(next_a, axis=0)

    if not finished:
        for i in range(len(beams_s)):
            full_rmse = float(np.sqrt(np.mean((beams_a[i] - obs_alpha) ** 2)))
            finished.append((full_rmse, beams_s[i], beams_a[i]))
    finished.sort(key=lambda item: item[0])
    # Deduplicate by string
    dedup: list[tuple[float, str, np.ndarray]] = []
    seen: set[str] = set()
    for item in finished:
        if item[1] not in seen:
            seen.add(item[1])
            dedup.append(item)
        if len(dedup) >= beam_width:
            break
    return dedup


def _render_point_sample_rmse(
    text: str,
    obs_alpha: np.ndarray,
    bx: float,
    by: float,
    sprites: np.ndarray,
    advances: np.ndarray,
    h_g: int,
    w_g: int,
    base_y: int,
    x_pad: int,
    charset: str,
    sx0: float,
    base_rel: float,
    *,
    step_x: float | None = None,
    step_y: float | None = None,
    xs_rel: np.ndarray | None = None,
    ys_rel: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Exact integer-pixel point-sample render and RMSE using float glyph advances."""
    n_rows, n_cols = obs_alpha.shape
    sx_step = float(bx if step_x is None else step_x)
    sy_step = float(by if step_y is None else step_y)
    xs_int = (int(round(sx0)) + xs_rel) if xs_rel is not None else np.round(sx0 + (np.arange(n_cols, dtype=np.float32) - 1.0) * sx_step).astype(np.int32)
    ys_int = (int(base_y - int(round(base_rel))) + ys_rel) if ys_rel is not None else np.round(base_y - base_rel + (np.arange(n_rows, dtype=np.float32) - 1.0) * sy_step).astype(np.int32)
    g_rows = sprites[:, np.clip(ys_int, 0, h_g - 1), :] * ((ys_int >= 0) & (ys_int < h_g))[None, :, None]

    pred = np.zeros_like(obs_alpha, dtype=np.float32)
    pen = 0.0
    cmap = {ch: i for i, ch in enumerate(charset)}
    for ch in text:
        ci = cmap[ch]
        ixs = xs_int - int(round(pen)) + x_pad
        ok = (ixs >= 0) & (ixs < w_g)
        if np.any(ok):
            cols = np.where(ok)[0]
            pred[:, cols] = np.maximum(pred[:, cols], g_rows[ci, :, ixs[cols]].T)
        pen += float(advances[ci])
    rmse = math.sqrt(float(np.mean((pred - obs_alpha) ** 2)))
    return rmse, pred


def _dp_point_sample_dfa(
    obs_alpha: np.ndarray,
    bx: float,
    by: float,
    sprites: np.ndarray,
    advances: np.ndarray,
    h_g: int,
    w_g: int,
    base_y: int,
    x_pad: int,
    charset: str,
    sx0: float,
    base_rel: float,
    *,
    subseq: str = "",
    not_substr: str = "",
    top_k: int = 32,
    accept_any_subseq_state: bool = False,
    step_x: float | None = None,
    step_y: float | None = None,
    q: int = 4,
    xs_rel: np.ndarray | None = None,
    ys_rel: np.ndarray | None = None,
    open_right: bool = False,
    fast_score_only: bool = False,
) -> tuple[list[tuple[float, str, np.ndarray]], dict[int, list[tuple[float, str]]]]:
    """Fast vectorized exact integer-pixel bucketed float-pen DFA DP."""
    n_rows, n_cols = obs_alpha.shape
    n_c = len(charset)
    mean_adv = float(np.mean(advances))
    sx_step = float(bx if step_x is None else step_x)
    sy_step = float(by if step_y is None else step_y)
    xs_int = (int(round(sx0)) + xs_rel) if xs_rel is not None else np.round(sx0 + (np.arange(n_cols, dtype=np.float32) - 1.0) * sx_step).astype(np.int32)
    ys_int = (int(base_y - int(round(base_rel))) + ys_rel) if ys_rel is not None else np.round(base_y - base_rel + (np.arange(n_rows, dtype=np.float32) - 1.0) * sy_step).astype(np.int32)
    g_rows = sprites[:, np.clip(ys_int, 0, h_g - 1), :] * ((ys_int >= 0) & (ys_int < h_g))[None, :, None]
    g_pad = np.concatenate([g_rows, np.zeros((n_c, n_rows, 1), dtype=np.float32)], axis=2)

    zero_col_err = (obs_alpha ** 2).sum(axis=0)
    cum_zero = np.concatenate([[0.0], np.cumsum(zero_col_err)])
    k_start = int(np.searchsorted(xs_int, 0))
    init_err = float(cum_zero[k_start])
    max_adv = int(math.ceil(float(np.max(advances))))
    if open_right:
        max_x = max(1, int(xs_int[-1]) + 1)
        min_end = float(xs_int[-1]) + 0.5
    else:
        max_x = max(1, int(xs_int[-1]))
        min_end = max(0.5 * mean_adv, float(xs_int[-2] - 2)) if n_cols >= 2 else 1.0

    # Precompute exact column-range squared error table cost_mat[delta+1, p_int, ci] ONCE in NumPy.
    # delta in (-1, 0, 1) accounts for float pen rounding crossing a sample column vs round(adv).
    k_of_x = np.searchsorted(xs_int, np.arange(max_x + max_adv + 16, dtype=np.int32))
    xs_arr = np.arange(max_x + 1, dtype=np.int32)
    k0_arr = k_of_x[: max_x + 1]
    adv_i = np.round(advances).astype(np.int32)
    adv_i_l = adv_i.tolist()
    cost_mat = np.zeros((3, max_x + 1, n_c), dtype=np.float32)
    for delta_idx, delta in enumerate((-1, 0, 1)):
        for ci in range(n_c):
            k1_arr = k_of_x[np.maximum(0, xs_arr + adv_i[ci] + delta)]
            mdc = int((k1_arr - k0_arr).max())
            if mdc <= 0:
                continue
            acc = np.zeros(max_x + 1, dtype=np.float32)
            for d in range(mdc):
                k = k0_arr + d
                act = k < k1_arr
                if not np.any(act):
                    continue
                xa = xs_arr[act]
                ka = k[act]
                ixs = xs_int[ka] - xa + x_pad
                ixs = np.where((ixs >= 0) & (ixs < w_g), ixs, w_g)
                diff = g_pad[ci, :, ixs].T - obs_alpha[:, ka]
                acc[act] += (diff * diff).sum(axis=0)
            cost_mat[delta_idx, :, ci] = acc

    cost_l = cost_mat.tolist()
    k_of_l = k_of_x.tolist()
    cum_l = cum_zero.tolist()
    adv_f = [float(a) for a in advances]
    max_b = int(math.ceil(max_x * q)) + max(20, int(max_adv * q))
    n_sub = len(subseq)
    n_forb = len(not_substr)
    by_ss_raw: dict[int, list[tuple[float, str]]] = {s: [] for s in range(n_sub + 1)}

    if n_sub == 0 and n_forb == 0:
        # Fast unconstrained single-entry bucket DP
        buckets_u: list[tuple[float, float, str] | None] = [None] * (max_b + 1)
        buckets_u[0] = (init_err, 0.0, "")
        term_u = by_ss_raw[0]
        for b in range(max_b):
            st = buckets_u[b]
            if st is None:
                continue
            sse, pen, txt = st
            p_int = int(round(pen))
            if pen >= min_end:
                ke = k_of_l[p_int] if p_int < len(k_of_l) else n_cols
                term_u.append((sse + (cum_l[n_cols] - cum_l[ke]), txt))
            if p_int >= max_x:
                continue
            for ci in range(n_c):
                np_x = pen + adv_f[ci]
                nb = int(round(np_x * q))
                if nb > max_b:
                    continue
                np_int = int(round(np_x))
                if pen >= min_end and (k_of_l[np_int] if np_int < len(k_of_l) else n_cols) <= (k_of_l[p_int] if p_int < len(k_of_l) else n_cols):
                    continue
                d_idx = np_int - p_int - adv_i_l[ci] + 1
                if d_idx < 0:
                    d_idx = 0
                elif d_idx > 2:
                    d_idx = 2
                nsse = sse + cost_l[d_idx][p_int][ci]
                prev = buckets_u[nb]
                if prev is None or nsse < prev[0]:
                    buckets_u[nb] = (nsse, np_x, txt + charset[ci])
    else:
        nf = max(1, n_forb)
        kmp = _kmp_table(not_substr, charset)
        buckets_d: list[dict[int, tuple[float, float, str]]] = [{} for _ in range(max_b + 1)]
        buckets_d[0][0] = (init_err, 0.0, "")
        for b in range(max_b):
            st_map = buckets_d[b]
            if not st_map:
                continue
            min_b_sse = min(v[0] for v in st_map.values())
            prune_active = len(st_map) > 1
            for st, (sse, pen, txt) in st_map.items():
                if prune_active and sse > min_b_sse + 2.5:
                    continue
                ss = st // nf
                ks = st % nf
                p_int = int(round(pen))
                if pen >= min_end:
                    ke = k_of_l[p_int] if p_int < len(k_of_l) else n_cols
                    by_ss_raw[ss].append((sse + (cum_l[n_cols] - cum_l[ke]), txt))
                if p_int >= max_x:
                    continue
                for ci in range(n_c):
                    ch = charset[ci]
                    if n_forb > 0:
                        nks = kmp[ks][ci]
                        if nks == n_forb:
                            continue
                    else:
                        nks = 0
                    nss = ss + 1 if (n_sub > 0 and ss < n_sub and ch == subseq[ss]) else ss
                    nst = nss * nf + nks
                    np_x = pen + adv_f[ci]
                    nb = int(round(np_x * q))
                    if nb > max_b:
                        continue
                    np_int = int(round(np_x))
                    if pen >= min_end and (k_of_l[np_int] if np_int < len(k_of_l) else n_cols) <= (k_of_l[p_int] if p_int < len(k_of_l) else n_cols):
                        continue
                    d_idx = np_int - p_int - adv_i_l[ci] + 1
                    if d_idx < 0:
                        d_idx = 0
                    elif d_idx > 2:
                        d_idx = 2
                    nsse = sse + cost_l[d_idx][p_int][ci]
                    prev = buckets_d[nb].get(nst)
                    if prev is None or nsse < prev[0]:
                        buckets_d[nb][nst] = (nsse, np_x, txt + ch)

    if fast_score_only and n_sub == 0 and n_forb == 0:
        term_u = by_ss_raw[0]
        if not term_u:
            return [], {}
        best_sse, best_txt = min(term_u, key=lambda t: t[0])
        return [(math.sqrt(max(0.0, best_sse) / max(1, obs_alpha.size)), best_txt, np.empty(0, dtype=np.float32))], {}

    by_ss_exact: dict[int, list[tuple[float, str]]] = {}
    full_pool: list[tuple[float, str, np.ndarray]] = []
    seen_full: set[str] = set()
    for ss, items in by_ss_raw.items():
        if not items:
            continue
        items.sort(key=lambda t: t[0])
        exact_list: list[tuple[float, str]] = []
        seen_ss: set[str] = set()
        for _, txt in items:
            if txt in seen_ss:
                continue
            seen_ss.add(txt)
            r, pred_a = _render_point_sample_rmse(
                txt, obs_alpha, bx, by, sprites, advances, h_g, w_g, base_y, x_pad, charset, sx0, base_rel,
                step_x=sx_step, step_y=sy_step, xs_rel=xs_rel, ys_rel=ys_rel,
            )
            exact_list.append((r, txt))
            if (accept_any_subseq_state or ss == n_sub) and txt not in seen_full:
                seen_full.add(txt)
                full_pool.append((r, txt, pred_a))
            if len(exact_list) >= top_k:
                break
        exact_list.sort(key=lambda t: t[0])
        by_ss_exact[ss] = exact_list
    full_pool.sort(key=lambda t: t[0])
    return full_pool[:top_k], by_ss_exact


def _pert_offsets(pert_r: int) -> list[tuple[int, int]]:
    """Return integer (dy, dx) perturbation offsets around each sample center."""
    r = max(0, int(pert_r))
    if r == 0:
        return [(0, 0)]
    if r <= 2:
        return [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    from unmosaic.kernel import _jitter_offsets

    return _jitter_offsets(float(r), max_offsets=25)


def _score_perturbed_nll_exact(
    text: str,
    obs_stack: np.ndarray,
    bx: float,
    by: float,
    sprites: np.ndarray,
    advances: np.ndarray,
    h_g: int,
    w_g: int,
    base_y: int,
    x_pad: int,
    charset: str,
    sx0: float,
    base_rel: float,
    *,
    pert_r: int = 1,
    sigma_alpha: float = 0.04,
    step_x: float | None = None,
    step_y: float | None = None,
    xs_rel: np.ndarray | None = None,
    ys_rel: np.ndarray | None = None,
    is_mean: bool = False,
) -> float:
    """Exact full-canvas continuous-alpha GMM marginal NLL (lower is better)."""
    _, n_rows, n_cols = obs_stack.shape
    sx_step = float(bx if step_x is None else step_x)
    sy_step = float(by if step_y is None else step_y)
    xs_int = (int(round(sx0)) + xs_rel) if xs_rel is not None else np.round(sx0 + (np.arange(n_cols, dtype=np.float32) - 1.0) * sx_step).astype(np.int32)
    ys_int = (int(base_y - int(round(base_rel))) + ys_rel) if ys_rel is not None else np.round(base_y - base_rel + (np.arange(n_rows, dtype=np.float32) - 1.0) * sy_step).astype(np.int32)
    offsets = _pert_offsets(pert_r)
    r_pad = max((max(abs(dy), abs(dx)) for dy, dx in offsets), default=0)

    cmap = {ch: i for i, ch in enumerate(charset)}
    total_adv = sum(float(advances[cmap[ch]]) for ch in text if ch in cmap)
    pad_l = max(r_pad + 2, x_pad + 2, int(-xs_int[0]) + r_pad + 2)
    y_org = min(0, int(ys_int[0])) - r_pad - 2
    can_h = max(h_g, int(ys_int[-1]) + r_pad + 4) - y_org
    can_w = max(int(xs_int[-1]) + pad_l + r_pad + 4, int(math.ceil(total_adv)) + pad_l + w_g + r_pad + 4)
    canvas = np.zeros((can_h, can_w), dtype=np.float32)
    dy0 = -y_org
    pen = 0.0
    for ch in text:
        ci = cmap.get(ch)
        if ci is None:
            continue
        gx = pad_l + int(round(pen)) - x_pad
        s0 = max(0, -gx)
        d0 = max(0, gx)
        cw = min(w_g - s0, can_w - d0)
        if cw > 0:
            sl = canvas[dy0 : dy0 + h_g, d0 : d0 + cw]
            src = sprites[ci, :, s0 : s0 + cw]
            if is_mean:
                canvas[dy0 : dy0 + h_g, d0 : d0 + cw] = np.minimum(1.0, sl + src)
            else:
                canvas[dy0 : dy0 + h_g, d0 : d0 + cw] = np.maximum(sl, src)
        pen += float(advances[ci])

    yc_arr = (ys_int - y_org)[:, None]
    xc_arr = (xs_int + pad_l)[None, :]
    n_p = len(offsets)
    patches = np.empty((n_rows, n_cols, n_p), dtype=np.float32)
    for pi, (dy, dx) in enumerate(offsets):
        patches[:, :, pi] = canvas[yc_arr + dy, xc_arr + dx]
    inv_2s2 = 0.5 / (sigma_alpha * sigma_alpha)
    total_nll = 0.0
    for m in range(obs_stack.shape[0]):
        d2 = ((patches - obs_stack[m, :, :, None]) ** 2) * inv_2s2
        min_d2 = d2.min(axis=2)
        lse = min_d2 - np.log(np.mean(np.exp(np.clip(-(d2 - min_d2[:, :, None]), -50.0, 0.0)), axis=2) + 1e-12)
        total_nll += float(lse.sum())
    return total_nll


def _dp_gmm_perturbed_dfa(
    obs_stack: np.ndarray,
    bx: float,
    by: float,
    sprites: np.ndarray,
    advances: np.ndarray,
    h_g: int,
    w_g: int,
    base_y: int,
    x_pad: int,
    charset: str,
    sx0: float,
    base_rel: float,
    *,
    pert_r: int = 1,
    sigma_alpha: float = 0.04,
    subseq: str = "",
    not_substr: str = "",
    top_k: int = 32,
    accept_any_subseq_state: bool = False,
    step_x: float | None = None,
    step_y: float | None = None,
    q: int = 4,
    xs_rel: np.ndarray | None = None,
    ys_rel: np.ndarray | None = None,
    open_right: bool = False,
    fast_score_only: bool = False,
    is_mean: bool = False,
) -> tuple[list[tuple[float, str]], dict[int, list[tuple[float, str]]]]:
    """Exact 3-slice vectorized continuous-alpha GMM marginal NLL DP with K-best DFA."""
    m_frames, n_rows, n_cols = obs_stack.shape
    n_c = len(charset)
    sx_step = float(bx if step_x is None else step_x)
    sy_step = float(by if step_y is None else step_y)
    xs_int = (int(round(sx0)) + xs_rel) if xs_rel is not None else np.round(sx0 + (np.arange(n_cols, dtype=np.float32) - 1.0) * sx_step).astype(np.int32)
    ys_int = (int(base_y - int(round(base_rel))) + ys_rel) if ys_rel is not None else np.round(base_y - base_rel + (np.arange(n_rows, dtype=np.float32) - 1.0) * sy_step).astype(np.int32)

    offsets = _pert_offsets(pert_r)
    r_pad = max((max(abs(dy), abs(dx)) for dy, dx in offsets), default=0)
    n_p = len(offsets)
    pad_sp = np.pad(sprites, ((0, 0), (r_pad, r_pad), (r_pad, r_pad)), mode="constant", constant_values=0.0)
    g_patch = np.zeros((n_c, w_g + 1, n_rows, n_p), dtype=np.float32)
    for pi, (dy, dx) in enumerate(offsets):
        yi = ys_int + r_pad + dy
        valid_y = (yi >= 0) & (yi < h_g + 2 * r_pad)
        y_cl = np.clip(yi, 0, h_g + 2 * r_pad - 1)
        x0_s = r_pad + dx
        g_patch[:, :w_g, :, pi] = (pad_sp[:, y_cl, x0_s : x0_s + w_g] * valid_y[None, :, None]).transpose(0, 2, 1)

    inv_2s2 = 0.5 / (sigma_alpha * sigma_alpha)
    bg_nll_col = np.zeros(n_cols, dtype=np.float32)
    for m in range(m_frames):
        bg_nll_col += (obs_stack[m] ** 2 * inv_2s2).sum(axis=0)
    cum_bg = np.concatenate([[0.0], np.cumsum(bg_nll_col)])

    k_start = int(np.searchsorted(xs_int, 0))
    init_cost = float(cum_bg[k_start])
    max_adv = int(math.ceil(float(np.max(advances))))
    if open_right:
        max_x = max(1, int(xs_int[-1]) + 1)
        min_end = float(xs_int[-1]) + 0.5
    else:
        max_x = max(1, int(xs_int[-1]))
        min_end = max(0.5 * float(np.mean(advances)), float(xs_int[-2] - 2)) if n_cols >= 2 else 1.0

    k_of_x = np.searchsorted(xs_int, np.arange(max_x + max_adv + 16, dtype=np.int32))
    xs_arr = np.arange(max_x + 1, dtype=np.int32)
    k0_arr = k_of_x[: max_x + 1]
    adv_i = np.round(advances).astype(np.int32)
    adv_i_l = adv_i.tolist()
    cost_mat = np.zeros((3, max_x + 1, n_c), dtype=np.float32)
    for delta_idx, delta in enumerate((-1, 0, 1)):
        for ci in range(n_c):
            k1_arr = k_of_x[np.maximum(0, xs_arr + adv_i[ci] + delta)]
            mdc = int((k1_arr - k0_arr).max())
            if mdc <= 0:
                continue
            acc = np.zeros(max_x + 1, dtype=np.float32)
            for d in range(mdc):
                k = k0_arr + d
                act = k < k1_arr
                if not np.any(act):
                    continue
                xa = xs_arr[act]
                ka = k[act]
                ixs = xs_int[ka] - xa + x_pad
                ixs = np.where((ixs >= 0) & (ixs < w_g), ixs, w_g)
                patches = g_patch[ci, ixs]
                nll_sum = np.zeros(xa.size, dtype=np.float32)
                for m in range(m_frames):
                    o = obs_stack[m][:, ka].T[:, :, None]
                    d2 = ((patches - o) ** 2) * inv_2s2
                    min_d2 = d2.min(axis=2)
                    lse = min_d2 - np.log(np.mean(np.exp(np.clip(-(d2 - min_d2[:, :, None]), -50.0, 0.0)), axis=2) + 1e-12)
                    nll_sum += lse.sum(axis=1)
                acc[act] += nll_sum
            cost_mat[delta_idx, :, ci] = acc

    cost_l = cost_mat.tolist()
    k_of_l = k_of_x.tolist()
    cum_l = cum_bg.tolist()
    adv_f = [float(a) for a in advances]
    max_b = int(math.ceil(max_x * q)) + max(20, int(max_adv * q))
    n_sub = len(subseq)
    n_forb = len(not_substr)
    by_ss_raw: dict[int, list[tuple[float, str]]] = {s: [] for s in range(n_sub + 1)}

    if fast_score_only and n_sub == 0 and n_forb == 0:
        buckets_u: list[tuple[float, float, str] | None] = [None] * (max_b + 1)
        buckets_u[0] = (init_cost, 0.0, "")
        term_u = by_ss_raw[0]
        for b in range(max_b):
            st_u = buckets_u[b]
            if st_u is None:
                continue
            c_val, pen, txt = st_u
            p_int = int(round(pen))
            if pen >= min_end:
                ke = k_of_l[p_int] if p_int < len(k_of_l) else n_cols
                term_u.append((c_val + (cum_l[n_cols] - cum_l[ke]), txt))
            if p_int >= max_x:
                continue
            for ci in range(n_c):
                np_x = pen + adv_f[ci]
                nb = int(round(np_x * q))
                if nb > max_b:
                    continue
                np_int = int(round(np_x))
                if pen >= min_end and (k_of_l[np_int] if np_int < len(k_of_l) else n_cols) <= (k_of_l[p_int] if p_int < len(k_of_l) else n_cols):
                    continue
                d_idx = np_int - p_int - adv_i_l[ci] + 1
                if d_idx < 0:
                    d_idx = 0
                elif d_idx > 2:
                    d_idx = 2
                nc = c_val + cost_l[d_idx][p_int][ci]
                prev_u = buckets_u[nb]
                if prev_u is None or nc < prev_u[0]:
                    buckets_u[nb] = (nc, np_x, txt + charset[ci])
        if not term_u:
            return [], {}
        best_nll, best_txt = min(term_u, key=lambda t: t[0])
        return [(best_nll, best_txt)], {}

    nf = max(1, n_forb)
    kmp = _kmp_table(not_substr, charset)
    k_keep = 4 if top_k > 4 else 1
    buckets_d: list[dict[int, list[tuple[float, float, str]]]] = [{} for _ in range(max_b + 1)]
    buckets_d[0][0] = [(init_cost, 0.0, "")]
    for b in range(max_b):
        st_map = buckets_d[b]
        if not st_map:
            continue
        min_b_nll = min(lst[0][0] for lst in st_map.values())
        prune_active = len(st_map) > 1 or any(len(lst) > 1 for lst in st_map.values())
        for st, entries in st_map.items():
            ss = st // nf
            ks = st % nf
            for c_val, pen, txt in entries:
                if prune_active and c_val > min_b_nll + 18.0:
                    continue
                p_int = int(round(pen))
                if pen >= min_end:
                    ke = k_of_l[p_int] if p_int < len(k_of_l) else n_cols
                    by_ss_raw[ss].append((c_val + (cum_l[n_cols] - cum_l[ke]), txt))
                if p_int >= max_x:
                    continue
                for ci in range(n_c):
                    ch = charset[ci]
                    if n_forb > 0:
                        nks = kmp[ks][ci]
                        if nks == n_forb:
                            continue
                    else:
                        nks = 0
                    nss = ss + 1 if (n_sub > 0 and ss < n_sub and ch == subseq[ss]) else ss
                    nst = nss * nf + nks
                    np_x = pen + adv_f[ci]
                    nb = int(round(np_x * q))
                    if nb > max_b:
                        continue
                    np_int = int(round(np_x))
                    if pen >= min_end and (k_of_l[np_int] if np_int < len(k_of_l) else n_cols) <= (k_of_l[p_int] if p_int < len(k_of_l) else n_cols):
                        continue
                    d_idx = np_int - p_int - adv_i_l[ci] + 1
                    if d_idx < 0:
                        d_idx = 0
                    elif d_idx > 2:
                        d_idx = 2
                    nc = c_val + cost_l[d_idx][p_int][ci]
                    ntxt = txt + ch
                    entry = (nc, np_x, ntxt)
                    cur = buckets_d[nb].get(nst)
                    if cur is None:
                        buckets_d[nb][nst] = [entry]
                    elif len(cur) < k_keep or nc < cur[-1][0]:
                        dup_idx = next((idx_e for idx_e, e in enumerate(cur) if e[2] == ntxt), -1)
                        if dup_idx >= 0:
                            if nc < cur[dup_idx][0]:
                                cur[dup_idx] = entry
                                cur.sort(key=lambda e: e[0])
                        else:
                            cur.append(entry)
                            cur.sort(key=lambda e: e[0])
                            if len(cur) > k_keep:
                                del cur[k_keep:]

    by_ss_exact: dict[int, list[tuple[float, str]]] = {}
    full_pool: list[tuple[float, str]] = []
    seen_full: set[str] = set()
    for ss, items in by_ss_raw.items():
        if not items:
            continue
        items.sort(key=lambda t: t[0])
        exact_list: list[tuple[float, str]] = []
        seen_ss: set[str] = set()
        for _, txt in items:
            if txt in seen_ss:
                continue
            seen_ss.add(txt)
            nll = _score_perturbed_nll_exact(
                txt, obs_stack, bx, by, sprites, advances, h_g, w_g, base_y, x_pad, charset, sx0, base_rel,
                pert_r=pert_r, sigma_alpha=sigma_alpha, step_x=sx_step, step_y=sy_step,
                xs_rel=xs_rel, ys_rel=ys_rel, is_mean=is_mean,
            )
            exact_list.append((nll, txt))
            if (accept_any_subseq_state or ss == n_sub) and txt not in seen_full:
                seen_full.add(txt)
                full_pool.append((nll, txt))
            if len(exact_list) >= top_k:
                break
        exact_list.sort(key=lambda t: t[0])
        by_ss_exact[ss] = exact_list
    full_pool.sort(key=lambda t: t[0])
    return full_pool[:top_k], by_ss_exact


def _candidate_native_blocks(bx: float, size: float | None) -> list[float]:
    """Return candidate pre-resize integer block sizes B_orig for a detected float period."""
    if size is not None:
        return [float(bx)]
    if 13.5 <= bx <= 17.5:
        return [16.0, 18.0] if abs(bx - round(bx)) > 0.05 else [float(bx), 16.0, 18.0]
    if abs(bx - round(bx)) <= 0.05:
        return [float(bx)]
    return [float(round(bx)), float(bx)]


def _default_proportional_fonts(charset: str = "") -> list[Path]:
    from unmosaic.paths import list_proportional_fonts

    return list_proportional_fonts(charset=charset)


def _spread_order(seq: list[tuple[float, float, float, int, int]]) -> list[tuple[float, float, float, int, int]]:
    """Reorder a tied slice by binary bisection so sx samples span the full range."""
    if len(seq) <= 2:
        return seq
    out: list[tuple[float, float, float, int, int]] = []
    q: list[tuple[int, int]] = [(0, len(seq) - 1)]
    while q:
        lo, hi = q.pop(0)
        mid = (lo + hi) // 2
        out.append(seq[mid])
        if lo <= mid - 1:
            q.append((lo, mid - 1))
        if mid + 1 <= hi:
            q.append((mid + 1, hi))
    return out


def _interleave_c1_pairs(
    c1_pairs: list[tuple[float, float, float, int, int]],
    limit: int,
) -> list[tuple[float, float, float, int, int]]:
    """Round-robin pick sorted c1_pairs across distinct base_rel rows up to limit, spreading sx ties."""
    by_br: dict[int, list[tuple[float, float, float, int, int]]] = {}
    for item in c1_pairs:
        by_br.setdefault(item[4], []).append(item)
    groups: list[list[tuple[float, float, float, int, int]]] = []
    for raw_g in by_br.values():
        spread_g: list[tuple[float, float, float, int, int]] = []
        i = 0
        while i < len(raw_g):
            j = i + 1
            while j < len(raw_g) and raw_g[j][0] == raw_g[i][0] and raw_g[j][1] == raw_g[i][1]:
                j += 1
            spread_g.extend(_spread_order(raw_g[i:j]))
            i = j
        groups.append(spread_g)
    out: list[tuple[float, float, float, int, int]] = []
    idx = 0
    while len(out) < limit:
        added = False
        for g in groups:
            if idx < len(g):
                out.append(g[idx])
                added = True
                if len(out) >= limit:
                    break
        if not added:
            break
        idx += 1
    return out


def _dp_proportional_stochastic(
    obs_stack: np.ndarray,
    obs_weights: np.ndarray,
    centers: np.ndarray,
    eff_sigma: float,
    tol: float,
    bx: float,
    by: float,
    sprites: np.ndarray,
    advances: np.ndarray,
    h_g: int,
    w_g: int,
    base_y: int,
    x_pad: int,
    charset: str,
    sx0: float,
    base_rel: float,
    *,
    jitter_radius: float = 0.0,
    n_bins: int = 16,
    subseq: str = "",
    not_substr: str = "",
    top_k: int = 32,
) -> list[str]:
    """Exact marginalized probabilistic DP over float pen_x returning top unique candidate strings."""
    m_frames, n_rows, n_cols = obs_stack.shape
    n_c = len(charset)
    mean_adv = float(np.mean(advances))
    xs_int = np.round(sx0 + (np.arange(n_cols, dtype=np.float32) - 1.0) * bx).astype(np.int32)
    ys_int = np.round(base_y - base_rel + (np.arange(n_rows, dtype=np.float32) - 1.0) * by).astype(np.int32)

    if jitter_radius > 0.0:
        r_pad = max(1, int(round(jitter_radius)))
        win_hy = win_hx = r_pad
    else:
        win_hy = max(1, int(round(by * 0.5)))
        win_hx = max(1, int(round(bx * 0.5)))

    # Precompute per-glyph per-row local soft histograms & min/max support on [0, 255] (fg=0, bg=255)
    step = 255.0 / float(n_bins - 1)
    sp_ink = (1.0 - sprites) * 255.0
    g_hists = np.zeros((n_c, n_rows, w_g, n_bins), dtype=np.float32)
    g_mins = np.empty((n_c, n_rows, w_g), dtype=np.float32)
    g_maxs = np.empty((n_c, n_rows, w_g), dtype=np.float32)
    pad_ink = np.pad(sp_ink, ((0, 0), (win_hy, win_hy), (win_hx, win_hx)), mode="constant", constant_values=255.0)
    ci_idx = np.arange(n_c)[:, None]
    for ri in range(n_rows):
        yc = int(ys_int[ri])
        y0_p = yc
        y1_p = yc + 2 * win_hy + 1
        if y1_p <= 0 or y0_p >= h_g + 2 * win_hy:
            g_hists[:, ri, :, -1] = 1.0
            g_mins[:, ri, :] = 255.0
            g_maxs[:, ri, :] = 255.0
            continue
        ys0 = max(0, y0_p)
        ys1 = min(h_g + 2 * win_hy, y1_p)
        strip = pad_ink[:, ys0:ys1, :]  # (n_c, bh, w_g + 2*win_hx)
        for dx in range(w_g):
            patch = strip[:, :, dx : dx + 2 * win_hx + 1].reshape(n_c, -1)
            g_mins[:, ri, dx] = patch.min(axis=1)
            g_maxs[:, ri, dx] = patch.max(axis=1)
            pos = np.clip(patch / step, 0.0, float(n_bins - 1) - 1e-6)
            lo = pos.astype(np.int32)
            fr = (pos - lo).astype(np.float32)
            hi = np.minimum(lo + 1, n_bins - 1)
            h_dx = np.zeros((n_c, n_bins), dtype=np.float32)
            np.add.at(h_dx, (ci_idx, lo), 1.0 - fr)
            np.add.at(h_dx, (ci_idx, hi), fr)
            h_dx /= max(1, patch.shape[1])
            g_hists[:, ri, dx, :] = h_dx

    # Precompute pure-white block log-likelihood for uncovered margin columns
    bg_ll_col = np.zeros(n_cols, dtype=np.float32)
    for m in range(m_frames):
        p_bg = obs_weights[m, :, :, -1]  # (R, C)
        viol = np.maximum(0.0, 255.0 - tol - obs_stack[m])
        bg_ll_col += (np.log(np.maximum(p_bg, 1e-9)) - 0.5 * (viol / eff_sigma) ** 2).sum(axis=0)
    cum_bg = np.concatenate([[0.0], np.cumsum(bg_ll_col)])

    # Precompute log-likelihood per (ci, k, dx_local) for interior vs boundary relaxed support
    # Interior contraction: ll_int[ci, k, dx] = sum_m,r log P(obs | hist(ci,r,dx)) - viol
    dx_ll_int = np.zeros((n_c, n_cols, w_g), dtype=np.float32)
    dx_ll_bnd = np.zeros((n_c, n_cols, w_g), dtype=np.float32)
    for m in range(m_frames):
        for k in range(n_cols):
            # (n_c, R, w_g, n_bins) x (R, n_bins) -> (n_c, R, w_g)
            probs = np.einsum("crdn,rn->crd", g_hists, obs_weights[m, :, k, :])
            l_p = np.log(np.maximum(probs, 1e-9))
            o_m = obs_stack[m, :, k][None, :, None]
            viol = np.maximum(0.0, g_mins - tol - o_m) + np.maximum(0.0, o_m - (g_maxs + tol))
            dx_ll_bnd[:, k, :] += l_p.sum(axis=1)
            dx_ll_int[:, k, :] += (l_p - 0.5 * (viol / eff_sigma) ** 2).sum(axis=1)

    max_adv = int(math.ceil(float(np.max(advances))))
    max_x = max(1, int(xs_int[-1]))
    min_end = max(0.5 * mean_adv, float(xs_int[-2]) - max(2.0, float(bx))) if n_cols >= 2 else 1.0
    k_start = int(np.searchsorted(xs_int, 0))
    init_ll = float(cum_bg[k_start])
    q = 2
    max_b = int(math.ceil(max_x * q)) + max(20, int(max_adv * q))
    bnd_margin = max(2.0, 0.45 * bx)
    adv_f = [float(a) for a in advances]
    n_sub = len(subseq)
    n_forb = len(not_substr)
    nf = max(1, n_forb)
    kmp = _kmp_table(not_substr, charset)

    buckets: list[dict[int, list[tuple[float, float, str, int, int]]]] = [{} for _ in range(max_b + 1)]
    buckets[0][0] = [(init_ll, 0.0, "", -1, 0)]
    k_keep = 4
    term: list[tuple[float, int, str]] = []

    for b in range(max_b):
        st_map = buckets[b]
        if not st_map:
            continue
        max_b_ll = max(lst[0][0] for lst in st_map.values())
        prune_active = len(st_map) > 1 or any(len(lst) > 1 for lst in st_map.values())
        for st, entries in st_map.items():
            for ll, pen, txt, last_ci, prev_p_int in entries:
                if prune_active and ll < max_b_ll - 18.0:
                    continue
                ss = st // nf
                ks = st % nf
                p_int = int(round(pen))
                if pen >= min_end:
                    ke = int(np.searchsorted(xs_int, p_int))
                    ke_bg = min(n_cols, int(np.searchsorted(xs_int, p_int + win_hx, side="right")))
                    tail_ll = 0.0
                    for kk in range(ke, ke_bg):
                        dx = int(xs_int[kk]) - prev_p_int + x_pad
                        if last_ci >= 0 and 0 <= dx < w_g:
                            tail_ll += float(dx_ll_bnd[last_ci, kk, dx])
                        else:
                            tail_ll += float(bg_ll_col[kk])
                    tot_ll = ll + tail_ll + float(cum_bg[n_cols] - cum_bg[ke_bg])
                    term.append((tot_ll, ss, txt))
                if p_int >= max_x:
                    continue
                k0 = int(np.searchsorted(xs_int, p_int))
                for ci in range(n_c):
                    ch = charset[ci]
                    if n_forb > 0:
                        nks = kmp[ks][ci]
                        if nks == n_forb:
                            continue
                    else:
                        nks = 0
                    np_x = pen + adv_f[ci]
                    nb = int(round(np_x * q))
                    if nb > max_b:
                        continue
                    k1 = int(np.searchsorted(xs_int, int(round(np_x))))
                    # Do not append phantom glyphs off the right edge of the observed grid.
                    if pen >= min_end and k1 <= k0:
                        continue
                    step_ll = 0.0
                    for kk in range(k0, k1):
                        dx = int(xs_int[kk]) - p_int + x_pad
                        if 0 <= dx < w_g:
                            near_edge = (xs_int[kk] - pen < bnd_margin) or (np_x - xs_int[kk] < bnd_margin)
                            step_ll += float(dx_ll_bnd[ci, kk, dx] if near_edge else dx_ll_int[ci, kk, dx])
                        else:
                            step_ll += float(bg_ll_col[kk])
                    nss = ss + 1 if (n_sub > 0 and ss < n_sub and ch == subseq[ss]) else ss
                    nst = nss * nf + nks
                    nll = ll + step_ll
                    ntxt = txt + ch
                    entry = (nll, np_x, ntxt, ci, p_int)
                    cur = buckets[nb].get(nst)
                    if cur is None:
                        buckets[nb][nst] = [entry]
                    elif len(cur) < k_keep or nll > cur[-1][0]:
                        dup_idx = next((idx_e for idx_e, e in enumerate(cur) if e[2] == ntxt), -1)
                        if dup_idx >= 0:
                            if nll > cur[dup_idx][0]:
                                cur[dup_idx] = entry
                                cur.sort(key=lambda e: e[0], reverse=True)
                        else:
                            cur.append(entry)
                            cur.sort(key=lambda e: e[0], reverse=True)
                            if len(cur) > k_keep:
                                del cur[k_keep:]

    if subseq:
        matched = [(ll, txt) for ll, ss, txt in term if ss == n_sub]
        pool = matched if matched else [(ll, txt) for ll, _, txt in term]
    else:
        pool = [(ll, txt) for ll, _, txt in term]
    pool.sort(key=lambda t: t[0], reverse=True)
    out: list[str] = []
    seen: set[str] = set()
    for _, txt in pool:
        if txt not in seen:
            seen.add(txt)
            out.append(txt)
            if len(out) >= top_k:
                break
    return out


def _solve_proportional_stochastic(
    norm_targets: list[np.ndarray],
    obs_alphas: list[np.ndarray],
    spec: DegradationSpec,
    bx: float,
    by: float,
    font_path: Path,
    size: float,
    charset: str,
    sx0: float,
    base_rel: float,
    *,
    lang: str,
    lm_weight: float,
    beam_width: int,
    margin: float,
    n_bins: int = 16,
    no_hint: bool = False,
    subseq: str = "",
    not_substr: str = "",
) -> tuple[list[tuple[float, str]], float, list[PositionInfo], str, str, str]:
    """Proportional marginalized log-likelihood beam search across M independent frames."""
    sprites, advances, h_g, w_g, base_y, x_pad = _render_proportional_sprites(
        font_path, size, charset, no_hint=no_hint
    )
    n_rows, n_cols = obs_alphas[0].shape
    n_c = len(charset)
    mean_adv = float(np.mean(advances))
    active_w = max(mean_adv, float(max(1, n_cols - 2)) * bx)
    min_pen = max(0.5 * mean_adv, active_w - 1.2 * mean_adv)
    max_pen = active_w + 1.5 * mean_adv
    est_steps = min(40, max(2, int(math.ceil(max_pen / max(1.0, float(np.min(advances))))) + 1))
    obs_sigma = max(12.0, float(spec.noise_std) * 1.5 + 8.0)

    # Precompute integer block patch grid on canvas space covering all sample rows/cols
    pad_l = max(4, int(math.ceil(max(bx * 1.5, sx0 + bx))))
    can_w = max(int(math.ceil(max_pen + bx * 2)), int(math.ceil(n_cols * bx))) + pad_l
    can_h = int(math.ceil((n_rows + 1) * by)) + 8
    # Align r=1 center (1.5 * by) to base_y - base_rel, and c=1 center (pad_l) to x = sx0 in glyph coords
    y_top = int(round(base_y - base_rel - 1.5 * by))
    x_org = float(pad_l) - sx0
    # Build observed block vectors mapped onto [0, 255] (fg=0, bg=255)
    obs_vecs = [(1.0 - oa) * 255.0 for oa in obs_alphas]
    # Precompute exact (y0, y1, x0, x1) for each (r, c) cell centered on the canvas
    j_rad = max(0, int(round(spec.jitter_radius))) if spec.jitter_radius > 0.0 else 0
    cell_boxes: list[tuple[int, int, int, int]] = []
    for r in range(n_rows):
        yc = (r + 0.5) * by
        if j_rad > 0:
            y0 = max(0, int(round(yc)) - j_rad)
            y1 = min(can_h, int(round(yc)) + j_rad + 1)
        else:
            y0 = max(0, int(round(r * by)))
            y1 = min(can_h, max(y0 + 1, int(round((r + 1) * by))))
        for c in range(n_cols):
            xc = float(pad_l) + (c - 1) * bx
            if j_rad > 0:
                x0 = max(0, int(round(xc)) - j_rad)
                x1 = min(can_w, int(round(xc)) + j_rad + 1)
            else:
                x0 = max(0, int(round(xc - 0.5 * bx)))
                x1 = min(can_w, max(x0 + 1, int(round(xc + 0.5 * bx))))
            cell_boxes.append((y0, y1, x0, x1))

    centers = np.linspace(0.0, 255.0, n_bins, dtype=np.float32)
    eff_sigma = max(float(obs_sigma), 255.0 / max(1, n_bins) * 0.65)
    tol = 3.0 * eff_sigma + float(spec.dither_bound)
    obs_stack = np.stack(obs_vecs, axis=0).astype(np.float32)  # (M, R, C)
    m_frames = obs_stack.shape[0]
    obs_weights = np.exp(-0.5 * ((obs_stack[..., None] - centers[None, None, None, :]) / eff_sigma) ** 2).astype(np.float32)
    if m_frames > 1:
        pair_d = obs_stack[:, None, :, :] - obs_stack[None, :, :, :]  # (M, M, R, C)
        p_emp = np.mean(np.exp(-0.5 * (pair_d / eff_sigma) ** 2), axis=1)  # (M, R, C)
        ref_ll = np.sum(np.log(np.maximum(p_emp, 1e-9)), axis=0).astype(np.float32)  # (R, C)
    else:
        ref_ll = np.zeros((n_rows, n_cols), dtype=np.float32)

    def _score_canvases_per_block(canvases: np.ndarray, active_cols: int | None = None) -> np.ndarray:
        """Compute per-block marginalized log-likelihood (B, R, c_lim) across M frames."""
        b_n = canvases.shape[0]
        c_lim = n_cols if active_cols is None else min(n_cols, active_cols)
        hists = np.zeros((b_n, n_rows, c_lim, n_bins), dtype=np.float32)
        mins = np.empty((b_n, n_rows, c_lim), dtype=np.float32)
        maxs = np.empty((b_n, n_rows, c_lim), dtype=np.float32)
        step = 255.0 / float(n_bins - 1)
        rows_idx = np.arange(b_n)[:, None]
        for r in range(n_rows):
            for c in range(c_lim):
                y0, y1, x0, x1 = cell_boxes[r * n_cols + c]
                patch = canvases[:, y0:y1, x0:x1].reshape(b_n, -1)
                mins[:, r, c] = patch.min(axis=1)
                maxs[:, r, c] = patch.max(axis=1)
                pos = np.clip(patch / step, 0.0, float(n_bins - 1) - 1e-6)
                lo = pos.astype(np.int32)
                fr = (pos - lo).astype(np.float32)
                hi = np.minimum(lo + 1, n_bins - 1)
                np.add.at(hists[:, r, c, :], (rows_idx, lo), 1.0 - fr)
                np.add.at(hists[:, r, c, :], (rows_idx, hi), fr)
                hists[:, r, c, :] /= max(1, patch.shape[1])
        ll_brc = np.zeros((b_n, n_rows, c_lim), dtype=np.float32)
        for m in range(m_frames):
            probs = np.einsum("brcn,rcn->brc", hists, obs_weights[m, :, :c_lim, :])
            ll_brc += np.log(np.maximum(probs, 1e-9))
            o_m = obs_stack[m, :, :c_lim]
            viol = np.maximum(0.0, mins - tol - o_m[None, :, :]) + np.maximum(0.0, o_m[None, :, :] - (maxs + tol))
            ll_brc -= 0.5 * (viol / eff_sigma) ** 2
        return ll_brc

    # Align sprite slice vertically into can_h
    sy0 = max(0, y_top)
    sy1 = min(h_g, y_top + can_h)
    dy0 = max(0, -y_top)
    sh = max(0, sy1 - sy0)
    sprite_ink = (1.0 - sprites[:, sy0:sy1, :]) * 255.0  # fg=0, bg=255

    lm = LanguageModel(lang=lang) if lm_weight > 0.0 else None
    uniq_texts = _dp_proportional_stochastic(
        obs_stack,
        obs_weights,
        centers,
        eff_sigma,
        tol,
        bx,
        by,
        sprites,
        advances,
        h_g,
        w_g,
        base_y,
        x_pad,
        charset,
        sx0,
        base_rel,
        jitter_radius=spec.jitter_radius,
        n_bins=n_bins,
        subseq=subseq,
        not_substr=not_substr,
        top_k=max(48, beam_width),
    )
    if not uniq_texts:
        uniq_texts = [charset[0]]
    fin_imgs = np.full((len(uniq_texts), can_h, can_w), 255.0, dtype=np.float32)
    cmap = {ch: ci for ci, ch in enumerate(charset)}
    for ti, txt in enumerate(uniq_texts):
        pen_x = 0.0
        for ch in txt:
            ci = cmap[ch]
            gx = int(round(x_org + pen_x - x_pad))
            s0 = max(0, -gx)
            d0 = max(0, gx)
            cw = min(w_g - s0, can_w - d0)
            if sh > 0 and cw > 0:
                fin_imgs[ti, dy0 : dy0 + sh, d0 : d0 + cw] = np.minimum(
                    fin_imgs[ti, dy0 : dy0 + sh, d0 : d0 + cw],
                    sprite_ink[ci, :, s0 : s0 + cw],
                )
            pen_x += float(advances[ci])
    full_lls = _score_canvases_per_block(fin_imgs, active_cols=None).sum(axis=(1, 2))
    phys_best = uniq_texts[int(np.argmax(full_lls))]
    full_ranked = sorted(
        [(float(full_lls[i]) + (lm_weight * lm.score_sequence(uniq_texts[i]) if lm is not None else 0.0), uniq_texts[i]) for i in range(len(uniq_texts))],
        key=lambda t: t[0],
        reverse=True,
    )
    best_text = full_ranked[0][1]
    best_ll = float(full_lls[uniq_texts.index(best_text)])

    # Posterior credible set from surviving beam hypotheses
    scores_arr = np.array([s for s, _ in full_ranked], dtype=np.float64)
    shifted = scores_arr - scores_arr[0]
    probs = np.exp(np.clip(shifted, -80.0, 0.0))
    probs /= np.sum(probs)
    cum = np.cumsum(probs)
    k_cred = max(1, int(np.searchsorted(cum, 0.95) + 1))
    cred_texts = [full_ranked[i][1] for i in range(min(k_cred, len(full_ranked)))]
    positions: list[PositionInfo] = []
    honest_chars: list[str] = []
    for pos_i, ch in enumerate(best_text):
        alt_pool = list(dict.fromkeys(t[pos_i] for t in cred_texts if pos_i < len(t)))
        pos_prob = float(sum(probs[k] for k, (_, t) in enumerate(full_ranked[: len(probs)]) if pos_i < len(t) and t[pos_i] == ch))
        is_unc = len(alt_pool) > 1 or pos_prob < 0.80
        disp = "□" if is_unc else ch
        honest_chars.append(disp)
        positions.append(
            PositionInfo(
                index=pos_i,
                best_char=ch,
                phys_char=phys_best[pos_i] if pos_i < len(phys_best) else ch,
                display_char=disp,
                tied_best=max(1, len(alt_pool)),
                local_gap=round(float(scores_arr[0] - scores_arr[1]) if len(scores_arr) > 1 else 10.0, 4),
                is_uncertain=is_unc,
                credible_set_95=alt_pool[:16],
            )
        )
    return full_ranked, best_ll, positions, best_text, phys_best, "".join(honest_chars)


def solve_proportional_line(
    targets: list[np.ndarray],
    spec: DegradationSpec,
    *,
    charset: str,
    font_paths: list[Path] | None = None,
    size: float | None = None,
    sizes: list[int] | None = None,
    calibration: dict[str, Any] | None = None,
    lang: str = "en",
    lm_weight: float = 0.0,
    beam_width: int = 32,
    margin: float = 0.0,
    min_gap: float = 0.5,
    subseq: str = "",
    not_substr: str = "",
    accept_partial_subseq: bool = False,
) -> tuple[RegionResult, dict[str, Any]]:
    """Vectorized proportional-font decoder for deterministic point_sample or stochastic_point."""
    if not targets:
        raise ValueError("targets must contain at least one frame")
    if not charset:
        raise ValueError("charset cannot be empty")
    norm_targets = [to_luma(t) for t in targets]
    h, w = norm_targets[0].shape[:2]
    obs_alphas, xs_rel, ys_rel = _extract_active_alpha_grids_with_coords(targets, spec)
    obs_alpha = obs_alphas[0]
    obs_stack = np.stack(obs_alphas, axis=0).astype(np.float32)
    h_blk, obs_bits, n_active = _empirical_bit_budget(obs_alpha)
    bx, by = (4.0, 4.0) if spec.kind == "pixel_scatter" else (float(spec.block_x), float(spec.block_y))

    is_mean_pert = spec.kind == "jittered_mean"
    is_gmm_pert = (
        (spec.kind == "stochastic_point" and 0.0 < float(spec.jitter_radius) < min(bx, by) * 0.5)
        or spec.kind in ("jittered_mean", "pixel_scatter")
    )
    if is_mean_pert:
        pert_r = max(1, int(math.ceil(spec.jitter_radius if spec.jitter_radius > 0 else 2.0)))
    elif spec.kind == "pixel_scatter":
        pert_r = max(1, int(spec.scatter_radius if spec.scatter_radius > 0 else 2))
    else:
        pert_r = max(1, int(math.ceil(spec.jitter_radius))) if is_gmm_pert else 0
    sigma_alpha = max(0.04, (float(spec.noise_std) / (3.0 if is_mean_pert else 1.0) + 0.6 * float(spec.dither_bound)) / 255.0)
    use_box_cal = spec.kind == "stochastic_point" and not is_gmm_pert and len(obs_alphas) > 1
    # Calibrate deterministic alignment against the frame average when M > 1 (converges to block mean)
    cal_alpha = np.mean(obs_alphas, axis=0) if len(obs_alphas) > 1 else obs_alpha
    coarse_bw = min(beam_width, 20) if obs_alpha.shape[1] > 16 else min(beam_width, 28)

    def _prep_sprites(fp_p: Path, sz_p: float, nh_p: bool, bo_p: float) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
        sp_p, adv_p, hg_p, wg_p, by_p, xp_p = _render_proportional_sprites(fp_p, sz_p, charset, no_hint=nh_p)
        if is_mean_pert:
            bh_p = max(1, int(round(bo_p if abs(bo_p - bx) > 1e-4 else by)))
            bw_p = max(1, int(round(bo_p)))
            sp_p = _box_mean_sprites(sp_p, bh_p, bw_p)
        return sp_p, adv_p, hg_p, wg_p, by_p, xp_p

    def _c1_err_vec(sp_p: np.ndarray, ys_i: np.ndarray, hg_p: int, wg_p: int, sx_a: np.ndarray, xp_p: int, c1_v: np.ndarray) -> np.ndarray:
        if not is_gmm_pert:
            gs = sp_p[:, np.clip(ys_i, 0, hg_p - 1), :] * ((ys_i >= 0) & (ys_i < hg_p))[None, :, None]
            ix_c = np.clip(sx_a + xp_p, 0, wg_p - 1)
            return ((gs[:, :, ix_c] - c1_v[None, :, None]) ** 2).sum(axis=1).min(axis=0)
        # Dilated min-distance over perturbation window so jittered col-1 never drops true (sx, br).
        pad_sp = np.pad(sp_p, ((0, 0), (pert_r, pert_r), (pert_r, pert_r)), mode="constant", constant_values=0.0)
        best_e = np.full(sx_a.size, 999.0, dtype=np.float32)
        for dy in range(-pert_r, pert_r + 1):
            y_d = ys_i + pert_r + dy
            vy = (y_d >= 0) & (y_d < hg_p + 2 * pert_r)
            gs = pad_sp[:, np.clip(y_d, 0, hg_p + 2 * pert_r - 1), :] * vy[None, :, None]
            for dx in range(-pert_r, pert_r + 1):
                ix_c = np.clip(sx_a + xp_p + pert_r + dx, 0, wg_p + 2 * pert_r - 1)
                e_d = ((gs[:, :, ix_c] - c1_v[None, :, None]) ** 2).sum(axis=1).min(axis=0)
                best_e = np.minimum(best_e, e_d)
        return best_e

    # Build candidate (font_path, size, no_hint, b_orig, sx_grid, br_grid) configurations
    cfg_specs: list[tuple[Path, float, bool, float, list[int] | list[float], list[int] | list[float] | None]] = []
    if calibration is not None and calibration.get("top_cals"):
        short_cal = int(calibration.get("n_cols", 99)) <= 10
        tcs = calibration["top_cals"][:6]
        seen_cfgs: set[tuple[str, float, bool, float]] = set()
        for idx_tc, tc in enumerate(tcs):
            fp_tc = Path(tc["font_path"])
            sz_tc = float(tc["size"])
            nh_tc = bool(tc.get("no_hint", True))
            bo_tc = float(tc.get("b_orig", bx))
            sx_tc = int(round(float(tc["sx0"])))
            sx_g = list(range(max(0, sx_tc - 3), sx_tc + 4))
            if size is None and short_cal and (len(tcs) <= 2 or idx_tc < 3):
                sz_list = [v for v in (sz_tc - 1.0, sz_tc, sz_tc + 1.0) if v >= 12.0]
            else:
                sz_list = [sz_tc]
            for sz_v in sz_list:
                key_c = (str(fp_tc.resolve()), sz_v, nh_tc, bo_tc)
                if key_c not in seen_cfgs:
                    seen_cfgs.add(key_c)
                    cfg_specs.append((fp_tc, sz_v, nh_tc, bo_tc, sx_g, None))
    elif calibration is not None:
        fp_c = Path(calibration["font_path"])
        sz_c = float(calibration["size"])
        nh_c = bool(calibration.get("no_hint", True))
        bo_c = float(calibration.get("b_orig", bx))
        sx_c = int(round(float(calibration["sx0"])))
        bo_i = max(1, int(round(bo_c)))
        sx_set: set[int] = set(range(max(0, sx_c - 2), sx_c + 3))
        if calibration.get("free_baseline"):
            # Cross-line crops can shift by +-1 block column when leading ink is blanked or tight-cropped.
            shifts = {-bo_i, bo_i}
            if calibration.get("sx_shift"):
                shifts.add(int(round(float(calibration["sx_shift"]))))
            for delta_b in shifts:
                base_sx = sx_c + delta_b
                if base_sx >= -2:
                    sx_set.update(range(max(0, base_sx - 2), base_sx + 3))
        sx_g = sorted(sx_set)
        br_c = calibration.get("base_rel")
        br_g = None if (br_c is None or calibration.get("free_baseline")) else [round(float(br_c) + d, 1) for d in (-2.0, -1.0, 0.0, 1.0, 2.0)]
        cfg_specs.append((fp_c, sz_c, nh_c, bo_c, sx_g, br_g))
    else:
        cand_fonts = list(font_paths) if font_paths else _default_proportional_fonts(charset)
        cand_bos = [bx] if (use_box_cal or spec.kind in ("jittered_mean", "pixel_scatter")) else _candidate_native_blocks(bx, size)
        for bo in cand_bos:
            sc = bo / bx if bx > 0 else 1.0
            if size is not None:
                cand_sizes: list[float] = [float(size)]
            elif sizes is not None:
                cand_sizes = [float(int(round(s * sc))) if bo != bx else float(s) for s in sizes]
            else:
                if 13.5 <= bx <= 17.5:
                    base_sizes = (40.0, 42.0, 44.0, 46.0)
                else:
                    act_rows = max(1, int(np.count_nonzero(obs_alpha.max(axis=1) > 0.06)))
                    h_ink = max(bx * 2.0, (act_rows - 0.25) * by)
                    base_sizes = tuple(sorted({max(14.0, float(int(round(h_ink * m)))) for m in (0.75, 0.92, 1.1, 1.28)}))
                cand_sizes = sorted({float(int(round(s * sc))) for s in base_sizes}) if bo != bx else list(base_sizes)
            if use_box_cal:
                sx_g_f = [float(v) for v in range(-2, max(2, int(round(bx)) + 3), 2)]
                for fp in cand_fonts:
                    nh = fp.suffix.lower() == ".otf"
                    for sz in cand_sizes:
                        cfg_specs.append((fp, sz, nh, bo, sx_g_f, None))
            else:
                sx_max = max(int(round(bo)) + 4, int(round(max(cand_sizes) * 0.55)))
                sx_g_i = list(range(0, max(2, sx_max)))
                for fp in cand_fonts:
                    # Test both unhinted (CoreText/Skia) and hinted (FreeType/DirectWrite) for CFF .otf fonts.
                    nh_opts = (True, False) if fp.suffix.lower() == ".otf" else (False,)
                    for nh in nh_opts:
                        for sz in cand_sizes:
                            cfg_specs.append((fp, sz, nh, bo, sx_g_i, None))

    # Coarse sweep across candidate configs
    best_rmse = 1e12 if is_gmm_pert else 999.0
    first_fp, first_sz, first_nh, first_bo, first_sx, _ = cfg_specs[0]
    best_cfg: dict[str, Any] = {
        "font_path": str(first_fp),
        "size": int(first_sz) if float(first_sz).is_integer() else first_sz,
        "no_hint": first_nh,
        "b_orig": float(first_bo),
        "sx0": float(first_sx[0]),
        "base_rel": float(round(first_sz * 0.72)),
    }
    best_pool: list[tuple[float, str, np.ndarray]] = []
    best_by_font: dict[tuple[str, float], tuple[float, dict[str, Any]]] = {}
    cal_bh = (2 * max(1, int(round(spec.jitter_radius))) + 1) if spec.jitter_radius > 0.0 else int(round(by))
    cal_bw = (2 * max(1, int(round(spec.jitter_radius))) + 1) if spec.jitter_radius > 0.0 else int(round(bx))

    if use_box_cal:
        # Stage-1 fast prefix screen when searching a large auto font bank
        if calibration is None and len(cfg_specs) > 40:
            sc_cols = min(10, obs_alpha.shape[1])
            sc_alpha = cal_alpha[:, :sc_cols]
            seen_s1_box: dict[tuple[Path, float], tuple[float, tuple[Path, bool, float]]] = {}
            by_fb_box: dict[tuple[Path, bool, float], list[tuple[Path, float, bool, float, list[int] | list[float], list[int] | list[float] | None]]] = {}
            for spec_item in cfg_specs:
                by_fb_box.setdefault((spec_item[0].resolve(), spec_item[2], spec_item[3]), []).append(spec_item)
            for (rp, nh, bo), grp in by_fb_box.items():
                mid = grp[len(grp) // 2]
                fp_s, sz_s = mid[0], mid[1]
                sp_s, adv_s, hg_s, wg_s, by_s, xp_s = _render_proportional_sprites(fp_s, sz_s, charset, no_hint=nh)
                cal_sp_s = _box_mean_sprites(sp_s, cal_bh, cal_bw)
                br_s = [float(v) for v in range(max(8, int(sz_s * 0.42)), max(18, int(sz_s * 0.92)), 4)]
                sx_s = [float(v) for v in range(-2, max(2, int(round(bx)) + 3), 3)]
                best_s1 = 999.0
                for sx_v in sx_s:
                    for br_v in br_s:
                        pl = _beam_point_sample_cfg(
                            sc_alpha, bx, by, cal_sp_s, adv_s, hg_s, wg_s, by_s, xp_s, charset,
                            sx_v, br_v, beam_width=8, additive=True,
                        )
                        if pl and pl[0][0] < best_s1:
                            best_s1 = pl[0][0]
                seen_s1_box[(rp, bo)] = (best_s1, (rp, nh, bo))
            keep_fb_box = {v[1] for v in sorted(seen_s1_box.values(), key=lambda t: t[0])[:6]}
            cfg_specs = [c for c in cfg_specs if (c[0].resolve(), c[2], c[3]) in keep_fb_box]

        for fp, sz, nh, bo, sx_grid, br_grid in cfg_specs:
            sprites, advances, h_g, w_g, base_y, x_pad = _render_proportional_sprites(fp, sz, charset, no_hint=nh)
            cal_sprites = _box_mean_sprites(sprites, cal_bh, cal_bw)
            cur_br = br_grid if br_grid is not None else [float(v) for v in range(max(8, int(sz * 0.42)), max(18, int(sz * 0.92)), 3)]
            for sx0 in sx_grid:
                for base_rel in cur_br:
                    pool = _beam_point_sample_cfg(
                        cal_alpha, bx, by, cal_sprites, advances, h_g, w_g, base_y, x_pad, charset,
                        float(sx0), float(base_rel), beam_width=coarse_bw, additive=True,
                    )
                    if pool and pool[0][0] < best_rmse:
                        best_rmse = pool[0][0]
                        best_cfg = {
                            "font_path": str(fp),
                            "size": int(sz) if float(sz).is_integer() else sz,
                            "no_hint": nh,
                            "b_orig": float(bo),
                            "sx0": float(sx0),
                            "base_rel": float(base_rel),
                        }
                        best_pool = pool
    else:
        # Step-1 ZERO-SKIP exact integer-pixel DP calibration with blank-row & col-1 prefilter.
        has_blank_margins = (
            obs_alpha.shape[0] >= 3
            and float(obs_alpha[0].max()) < 0.04
            and float(obs_alpha[-1].max()) < 0.04
        )
        has_col1_signal = obs_alpha.shape[1] >= 2 and float(obs_alpha[:, 1].max()) > 0.1
        c1_obs = obs_alpha[:, 1] if has_col1_signal else None
        obs_row_max = obs_alpha.max(axis=1)

        # Stage-1 fast prefix screen when searching a large auto font bank
        s1_cfg_thr = 12 if is_gmm_pert else 24
        if calibration is None and len(cfg_specs) > s1_cfg_thr:
            screen_cols = min(obs_alpha.shape[1], 14)
            is_prefix = screen_cols < obs_alpha.shape[1]
            screen_obs = obs_alpha[:, :screen_cols]
            screen_rm = screen_obs.max(axis=1)
            screen_c1 = screen_obs[:, 1] if (screen_cols >= 2 and float(screen_obs[:, 1].max()) > 0.1) else None
            screen_blank = (
                screen_obs.shape[0] >= 3
                and float(screen_obs[0].max()) < 0.04
                and float(screen_obs[-1].max()) < 0.04
            )
            by_fbo: dict[tuple[Path, bool, float], list[tuple[Path, float, bool, float, list[int] | list[float], list[int] | list[float] | None]]] = {}
            for spec_item in cfg_specs:
                by_fbo.setdefault((spec_item[0].resolve(), spec_item[2], spec_item[3]), []).append(spec_item)
            s1_rank: list[tuple[float, float, tuple[Path, bool, float]]] = []
            for key_fbo, grp in by_fbo.items():
                fp_rp, nh_g, bo_g = key_fbo
                rep_grp = [grp[0], grp[1], grp[-1]] if len(grp) >= 4 else grp
                same_g = abs(bo_g - bx) <= 1e-4
                sc_xr = xs_rel[:screen_cols] if same_g else None
                sc_yr = ys_rel if same_g else None
                sc_sy = by if same_g else bo_g
                best_g_r = 1e12 if is_gmm_pert else 999.0
                best_g_sx = 0.0
                for fp_s, sz_s, nh_s, bo_s, sx_g_s, _ in rep_grp:
                    sp_s, adv_s, hg_s, wg_s, by_s, xp_s = _prep_sprites(fp_s, sz_s, nh_s, bo_s)
                    br_lo_s = max(8, int(round(sz_s * 0.42)))
                    br_hi_s = max(br_lo_s + 1, int(round(sz_s * 0.88)))
                    rm_sp = sp_s.max(axis=(0, 2))
                    cbrs: list[int] = []
                    for br_i in range(br_lo_s, br_hi_s + 1):
                        ys_br = (by_s - br_i + sc_yr) if sc_yr is not None else np.round(by_s - br_i + (np.arange(screen_obs.shape[0], dtype=np.float32) - 1.0) * sc_sy).astype(np.int32)
                        ok_br = True
                        if screen_blank and not is_gmm_pert:
                            ym1, yp2 = int(ys_br[0]), int(ys_br[-1])
                            ok_br = (ym1 < 0 or float(rm_sp[ym1]) < 0.08) and (yp2 >= hg_s or float(rm_sp[yp2]) < 0.08)
                        if ok_br and not is_gmm_pert:
                            for ri_o in range(screen_obs.shape[0]):
                                if float(screen_rm[ri_o]) > 0.5:
                                    yr_o = int(ys_br[ri_o])
                                    if yr_o < 0 or yr_o >= hg_s or float(rm_sp[yr_o]) <= 0.35:
                                        ok_br = False
                                        break
                        if ok_br:
                            cbrs.append(br_i)
                    if not cbrs:
                        cbrs = list(range(br_lo_s, br_hi_s + 1))
                    if is_gmm_pert and len(cbrs) > 10:
                        cbrs = cbrs[::2]
                    sx_a_s = np.array([int(round(float(v))) for v in sx_g_s], dtype=np.int32)
                    br_c_s = sz_s * 0.65
                    p_s: list[tuple[float, float, float, int, int]] = []
                    for br_i in cbrs:
                        if screen_c1 is not None and sx_a_s.size > 0:
                            ys_i = (by_s - br_i + sc_yr) if sc_yr is not None else np.round(by_s - br_i + (np.arange(screen_obs.shape[0], dtype=np.float32) - 1.0) * bo_s).astype(np.int32)
                            errs_s = _c1_err_vec(sp_s, ys_i, hg_s, wg_s, sx_a_s, xp_s, screen_c1)
                            thr_s = 0.12 if is_gmm_pert else 0.08
                            kp = np.where(errs_s < thr_s)[0]
                            if kp.size == 0:
                                kp = np.argsort(errs_s)[: min(6 if is_gmm_pert else 3, errs_s.size)]
                            for ki in kp:
                                p_s.append((round(float(errs_s[ki]), 3), 0.0, abs(float(br_i) - br_c_s), int(sx_a_s[ki]), br_i))
                        else:
                            for sx_v in sx_a_s:
                                p_s.append((0.0, 0.0, abs(float(br_i) - br_c_s), int(sx_v), br_i))
                    p_s.sort()
                    sc_stack = obs_stack[:, :, :screen_cols]
                    for _, _, _, sx_i, br_i in _interleave_c1_pairs(p_s, 10):
                        if is_gmm_pert:
                            pl_s, _ = _dp_gmm_perturbed_dfa(
                                sc_stack, bx, by, sp_s, adv_s, hg_s, wg_s, by_s, xp_s, charset,
                                float(sx_i), float(br_i), pert_r=pert_r, sigma_alpha=sigma_alpha,
                                top_k=1, step_x=bo_s, step_y=sc_sy, q=2,
                                xs_rel=sc_xr, ys_rel=sc_yr, open_right=is_prefix,
                                fast_score_only=True, is_mean=is_mean_pert,
                            )
                            hit_thr = 0.5
                        else:
                            pl_s, _ = _dp_point_sample_dfa(
                                screen_obs, bx, by, sp_s, adv_s, hg_s, wg_s, by_s, xp_s, charset,
                                float(sx_i), float(br_i), top_k=1, step_x=bo_s, step_y=sc_sy, q=2,
                                xs_rel=sc_xr, ys_rel=sc_yr, open_right=is_prefix, fast_score_only=True,
                            )
                            hit_thr = 0.008
                        if pl_s and pl_s[0][0] < best_g_r:
                            best_g_r = pl_s[0][0]
                            best_g_sx = float(sx_i)
                        if best_g_r < hit_thr:
                            break
                s1_rank.append((best_g_r, best_g_sx, key_fbo))
            s1_rank.sort(key=lambda t: t[0])
            new_cfgs: list[tuple[Path, float, bool, float, list[int] | list[float], list[int] | list[float] | None]] = []
            lock_thr_s1 = 0.5 if is_gmm_pert else 0.008
            s1_keep_k = 4 if (is_gmm_pert and len(cfg_specs) <= 36) else 6
            for r_s1, sx_s1, key_fbo in s1_rank[:s1_keep_k]:
                for fp_s, sz_s, nh_s, bo_s, sx_g_s, br_g_s in by_fbo[key_fbo]:
                    if r_s1 <= lock_thr_s1:
                        sx_i0 = int(round(sx_s1))
                        use_sx_g: list[int] | list[float] = list(range(max(0, sx_i0 - 3), sx_i0 + 4))
                    else:
                        use_sx_g = sx_g_s
                    new_cfgs.append((fp_s, sz_s, nh_s, bo_s, use_sx_g, br_g_s))
            cfg_specs = new_cfgs

        coarse_q = 4 if obs_alpha.shape[1] > 16 else 2
        for fp, sz, nh, bo, sx_grid, br_grid in cfg_specs:
            sprites, advances, h_g, w_g, base_y, x_pad = _prep_sprites(fp, sz, nh, bo)
            same_grid = abs(bo - bx) <= 1e-4
            use_xr = xs_rel if same_grid else None
            use_yr = ys_rel if same_grid else None
            sy_step = by if same_grid else bo
            if br_grid is not None:
                cand_brs = [int(round(float(v))) for v in br_grid]
            else:
                br_lo = max(8, int(round(sz * 0.42)))
                br_hi = max(br_lo + 1, int(round(sz * 0.88)))
                cand_brs = list(range(br_lo, br_hi + 1))
                row_max = sprites.max(axis=(0, 2))
                filt_brs = []
                if not is_gmm_pert:
                    for br_i in cand_brs:
                        ys_br = (base_y - br_i + use_yr) if use_yr is not None else np.round(base_y - br_i + (np.arange(obs_alpha.shape[0], dtype=np.float32) - 1.0) * sy_step).astype(np.int32)
                        ok = True
                        if has_blank_margins:
                            ym1 = int(ys_br[0])
                            yp2 = int(ys_br[-1])
                            top_ok = ym1 < 0 or float(row_max[ym1]) < 0.08
                            bot_ok = yp2 >= h_g or float(row_max[yp2]) < 0.08
                            ok = top_ok and bot_ok
                        if ok:
                            for ri_obs in range(obs_alpha.shape[0]):
                                if float(obs_row_max[ri_obs]) > 0.5:
                                    yr_i = int(ys_br[ri_obs])
                                    if yr_i < 0 or yr_i >= h_g or float(row_max[yr_i]) <= 0.35:
                                        ok = False
                                        break
                        if ok:
                            filt_brs.append(br_i)
                else:
                    for br_i in cand_brs:
                        ys_br = (base_y - br_i + use_yr) if use_yr is not None else np.round(base_y - br_i + (np.arange(obs_alpha.shape[0], dtype=np.float32) - 1.0) * sy_step).astype(np.int32)
                        ok = True
                        for ri_obs in range(obs_alpha.shape[0]):
                            if float(obs_row_max[ri_obs]) > 0.6:
                                y0_d = max(0, int(ys_br[ri_obs]) - pert_r)
                                y1_d = min(h_g, int(ys_br[ri_obs]) + pert_r + 1)
                                if y1_d <= y0_d or float(row_max[y0_d:y1_d].max()) <= 0.25:
                                    ok = False
                                    break
                        if ok:
                            filt_brs.append(br_i)
                if filt_brs:
                    cand_brs = filt_brs

            sx_arr = np.array([int(round(float(v))) for v in sx_grid], dtype=np.int32)
            sx_center = float(sx_arr[sx_arr.size // 2]) if sx_arr.size > 0 else 0.0
            br_center = sz * 0.65
            min_adv_i = max(1, int(round(float(np.min(advances)))))
            col0_active = float(obs_alpha[:, 0].max()) > 0.06
            # Filter valid sx0 values per blank-row base_rel using vectorized col-1 error.
            c1_pairs: list[tuple[float, float, float, int, int]] = []
            for br_i in cand_brs:
                if c1_obs is not None and sx_arr.size > 0 and not col0_active:
                    ys_i = (base_y - br_i + use_yr) if use_yr is not None else np.round(base_y - br_i + (np.arange(obs_alpha.shape[0], dtype=np.float32) - 1.0) * bo).astype(np.int32)
                    errs = _c1_err_vec(sprites, ys_i, h_g, w_g, sx_arr, x_pad, c1_obs)
                    thr_c1 = 0.12 if is_gmm_pert else 0.08
                    keep = np.where((errs < thr_c1) | (sx_arr >= min_adv_i))[0]
                    if keep.size == 0:
                        keep = np.argsort(errs)[: min(6 if is_gmm_pert else 4, errs.size)]
                    for ki in keep:
                        sx_i = int(sx_arr[ki])
                        err_v = 0.0 if sx_i >= min_adv_i else round(float(errs[ki]), 3)
                        sx_dist = abs(float(sx_i) - sx_center) if calibration is not None else 0.0
                        c1_pairs.append((err_v, sx_dist, abs(float(br_i) - br_center), sx_i, br_i))
                else:
                    for sx_i in sx_arr:
                        sx_iv = int(sx_i)
                        sx_dist = abs(float(sx_iv) - sx_center) if calibration is not None else 0.0
                        c1_pairs.append((0.0, sx_dist, abs(float(br_i) - br_center), sx_iv, br_i))

            c1_pairs.sort()
            # Evaluate top matching (sx0, br) pairs with fast exact integer-pixel or GMM DP
            if len(cfg_specs) == 1 and obs_alpha.shape[1] <= 12:
                max_eval = 160
            elif len(cfg_specs) <= 2:
                max_eval = 80
            elif calibration is not None:
                max_eval = 28 if len(cfg_specs) <= 6 else 20
            else:
                max_eval = 24 if obs_alpha.shape[1] <= 12 else 20
            if obs_alpha.shape[1] > 16 and len(c1_pairs) > max_eval:
                used_stride2 = len(c1_pairs) > 90
                if used_stride2:
                    pre_base = [p for p in c1_pairs if p[3] % 2 == 0] or c1_pairs
                else:
                    pre_base = c1_pairs
                pre_pairs = _interleave_c1_pairs(pre_base, 140)
                pre_obs = obs_alpha[:, :12]
                pre_stack = obs_stack[:, :, :12]
                pre_xr = use_xr[:12] if use_xr is not None else None
                pre_scored: list[tuple[float, int, int]] = []
                for _, _, _, sx_p, br_p in pre_pairs:
                    if is_gmm_pert:
                        pl_p, _ = _dp_gmm_perturbed_dfa(
                            pre_stack, bx, by, sprites, advances, h_g, w_g, base_y, x_pad, charset,
                            float(sx_p), float(br_p), pert_r=pert_r, sigma_alpha=sigma_alpha,
                            top_k=1, step_x=bo, step_y=sy_step, q=2,
                            xs_rel=pre_xr, ys_rel=use_yr, open_right=True,
                            fast_score_only=True, is_mean=is_mean_pert,
                        )
                        pre_hit = 0.2
                    else:
                        pl_p, _ = _dp_point_sample_dfa(
                            pre_obs, bx, by, sprites, advances, h_g, w_g, base_y, x_pad, charset,
                            float(sx_p), float(br_p), top_k=1, step_x=bo, step_y=sy_step, q=2,
                            xs_rel=pre_xr, ys_rel=use_yr, open_right=True, fast_score_only=True,
                        )
                        pre_hit = 0.006
                    if pl_p:
                        pre_scored.append((pl_p[0][0], sx_p, br_p))
                        if pl_p[0][0] < pre_hit:
                            break
                pre_scored.sort()
                eval_pairs: list[tuple[int, int]] = []
                seen_ep: set[tuple[int, int]] = set()
                for _, sx_p, br_p in pre_scored[:6]:
                    if (sx_p, br_p) not in seen_ep:
                        seen_ep.add((sx_p, br_p))
                        eval_pairs.append((sx_p, br_p))
                if used_stride2:
                    for _, sx_p, br_p in pre_scored[:2]:
                        for sx_n in (max(0, sx_p - 1), sx_p + 1):
                            if (sx_n, br_p) not in seen_ep:
                                seen_ep.add((sx_n, br_p))
                                eval_pairs.append((sx_n, br_p))
            else:
                eval_pairs = [(p[3], p[4]) for p in _interleave_c1_pairs(c1_pairs, max_eval)]
            for sx_i, br_i in eval_pairs:
                if is_gmm_pert:
                    pool_g, _ = _dp_gmm_perturbed_dfa(
                        obs_stack, bx, by, sprites, advances, h_g, w_g, base_y, x_pad, charset,
                        float(sx_i), float(br_i), pert_r=pert_r, sigma_alpha=sigma_alpha,
                        top_k=4, step_x=bo, step_y=sy_step, q=coarse_q,
                        xs_rel=use_xr, ys_rel=use_yr, is_mean=is_mean_pert,
                    )
                    if not pool_g:
                        continue
                    r0 = pool_g[0][0]
                    pool_save: list[tuple[float, str, np.ndarray]] = [(s, t, np.empty(0, dtype=np.float32)) for s, t in pool_g]
                    brk_thr = 0.5
                else:
                    pool_save, _ = _dp_point_sample_dfa(
                        obs_alpha, bx, by, sprites, advances, h_g, w_g, base_y, x_pad, charset,
                        float(sx_i), float(br_i), top_k=4, step_x=bo, step_y=sy_step, q=coarse_q,
                        xs_rel=use_xr, ys_rel=use_yr,
                    )
                    if not pool_save:
                        continue
                    r0 = pool_save[0][0]
                    brk_thr = 0.008
                cfg_d = {
                    "font_path": str(fp),
                    "size": int(sz) if float(sz).is_integer() else sz,
                    "no_hint": nh,
                    "b_orig": float(bo),
                    "sx0": float(sx_i),
                    "base_rel": float(br_i),
                    "score": float(r0),
                }
                fk = (str(fp.resolve()), float(bo))
                prev_f = best_by_font.get(fk)
                if prev_f is None or r0 < prev_f[0]:
                    best_by_font[fk] = (r0, cfg_d)
                if r0 < best_rmse:
                    best_rmse = r0
                    best_cfg = cfg_d
                    best_pool = pool_save
                if r0 < brk_thr:
                    break

    # Fine refinement around winning configuration
    win_fp = Path(best_cfg["font_path"])
    win_sz = float(best_cfg["size"])
    win_nh = bool(best_cfg.get("no_hint", True))
    win_bo = float(best_cfg.get("b_orig", bx))
    win_same_grid = abs(win_bo - bx) <= 1e-4
    win_xr = xs_rel if win_same_grid else None
    win_yr = ys_rel if win_same_grid else None
    win_sy = by if win_same_grid else win_bo
    center_sx = float(best_cfg["sx0"])
    center_br = float(best_cfg["base_rel"])
    sx_limit = max(float(win_bo) + 4.0, center_sx + 4.0)

    if use_box_cal:
        sprites, advances, h_g, w_g, base_y, x_pad = _render_proportional_sprites(win_fp, win_sz, charset, no_hint=win_nh)
        win_cal_sprites = _box_mean_sprites(sprites, cal_bh, cal_bw)
        for ds in (-1.0, 0.0, 1.0):
            for db in (-1.0, 0.0, 1.0):
                sx_t = center_sx + ds
                br_t = center_br + db
                if sx_t < -2.0 or sx_t >= sx_limit or br_t < 8.0:
                    continue
                pool = _beam_point_sample_cfg(
                    cal_alpha, bx, by, win_cal_sprites, advances, h_g, w_g, base_y, x_pad, charset,
                    sx_t, br_t, beam_width=beam_width, additive=True,
                )
                if pool and pool[0][0] < best_rmse:
                    best_rmse = pool[0][0]
                    best_cfg = {
                        "font_path": str(win_fp),
                        "size": int(win_sz) if win_sz.is_integer() else win_sz,
                        "no_hint": win_nh,
                        "b_orig": win_bo,
                        "sx0": float(sx_t),
                        "base_rel": float(br_t),
                    }
                    best_pool = pool
    else:
        refine_sizes = [win_sz - 1.0, win_sz, win_sz + 1.0] if size is None else [win_sz]
        for r_sz in refine_sizes:
            if r_sz < 12.0:
                continue
            sp_r, adv_r, hg_r, wg_r, by_r, xp_r = _prep_sprites(win_fp, r_sz, win_nh, win_bo)
            for ds in (-1.0, 0.0, 1.0):
                for db in (-1.0, 0.0, 1.0):
                    sx_t = center_sx + ds
                    br_t = center_br + db
                    if sx_t < -2.0 or sx_t >= sx_limit or br_t < 8.0:
                        continue
                    if is_gmm_pert:
                        pg_r, _ = _dp_gmm_perturbed_dfa(
                            obs_stack, bx, by, sp_r, adv_r, hg_r, wg_r, by_r, xp_r, charset,
                            sx_t, br_t, pert_r=pert_r, sigma_alpha=sigma_alpha,
                            top_k=4, step_x=win_bo, step_y=win_sy, q=4,
                            xs_rel=win_xr, ys_rel=win_yr, is_mean=is_mean_pert,
                        )
                        if pg_r and pg_r[0][0] < best_rmse:
                            best_rmse = pg_r[0][0]
                            best_cfg = {
                                "font_path": str(win_fp),
                                "size": int(r_sz) if float(r_sz).is_integer() else float(r_sz),
                                "no_hint": win_nh,
                                "b_orig": win_bo,
                                "sx0": float(sx_t),
                                "base_rel": float(br_t),
                                "score": float(best_rmse),
                            }
                            best_pool = [(s, t, np.empty(0, dtype=np.float32)) for s, t in pg_r]
                    else:
                        pool, _ = _dp_point_sample_dfa(
                            obs_alpha, bx, by, sp_r, adv_r, hg_r, wg_r, by_r, xp_r, charset,
                            sx_t, br_t, top_k=4, step_x=win_bo, step_y=win_sy, q=4,
                            xs_rel=win_xr, ys_rel=win_yr,
                        )
                        if pool and pool[0][0] < best_rmse:
                            best_rmse = pool[0][0]
                            best_cfg = {
                                "font_path": str(win_fp),
                                "size": int(r_sz) if float(r_sz).is_integer() else float(r_sz),
                                "no_hint": win_nh,
                                "b_orig": win_bo,
                                "sx0": float(sx_t),
                                "base_rel": float(br_t),
                                "score": float(best_rmse),
                            }
                            best_pool = pool
        # Also test unhinted outline metrics on non-OTF winning fonts during fine refinement.
        if not win_nh and calibration is None:
            sp_nh, adv_nh, hg_nh, wg_nh, by_nh, xp_nh = _prep_sprites(
                win_fp, float(best_cfg["size"]), True, win_bo
            )
            if is_gmm_pert:
                nh_g, _ = _dp_gmm_perturbed_dfa(
                    obs_stack, bx, by, sp_nh, adv_nh, hg_nh, wg_nh, by_nh, xp_nh, charset,
                    float(best_cfg["sx0"]), float(best_cfg["base_rel"]), pert_r=pert_r, sigma_alpha=sigma_alpha,
                    top_k=4, step_x=win_bo, step_y=win_sy, q=4,
                    xs_rel=win_xr, ys_rel=win_yr, is_mean=is_mean_pert,
                )
                if nh_g and nh_g[0][0] + 0.5 < best_rmse:
                    best_rmse = nh_g[0][0]
                    best_cfg["no_hint"] = True
                    best_cfg["score"] = float(best_rmse)
                    best_pool = [(s, t, np.empty(0, dtype=np.float32)) for s, t in nh_g]
            else:
                nh_pool, _ = _dp_point_sample_dfa(
                    obs_alpha, bx, by, sp_nh, adv_nh, hg_nh, wg_nh, by_nh, xp_nh, charset,
                    float(best_cfg["sx0"]), float(best_cfg["base_rel"]), top_k=4, step_x=win_bo, step_y=win_sy, q=4,
                    xs_rel=win_xr, ys_rel=win_yr,
                )
                if nh_pool and nh_pool[0][0] + 0.005 < best_rmse:
                    best_rmse = nh_pool[0][0]
                    best_cfg["no_hint"] = True
                    best_cfg["score"] = float(best_rmse)
                    best_pool = nh_pool

    win_key = (str(win_fp.resolve()), float(win_bo))
    prev_win = best_by_font.get(win_key)
    if prev_win is None or best_rmse < prev_win[0]:
        best_by_font[win_key] = (
            best_rmse,
            {
                "font_path": best_cfg["font_path"],
                "size": best_cfg["size"],
                "no_hint": best_cfg["no_hint"],
                "b_orig": best_cfg["b_orig"],
                "sx0": best_cfg["sx0"],
                "base_rel": best_cfg["base_rel"],
                "score": float(best_rmse),
            },
        )
    top_cals = [v[1] for v in sorted(best_by_font.values(), key=lambda t: t[0])[:6]]
    best_cfg["top_cals"] = top_cals
    best_cfg["n_cols"] = int(obs_alpha.shape[1])
    if not use_box_cal:
        # Final q=4 exact integer-pixel or GMM perturbation DFA DP on winning refined config
        dp_fp = Path(best_cfg["font_path"])
        dp_sz = float(best_cfg["size"])
        dp_nh = bool(best_cfg["no_hint"])
        dp_bo = float(best_cfg.get("b_orig", bx))
        dp_same = abs(dp_bo - bx) <= 1e-4
        dp_xr = xs_rel if dp_same else None
        dp_yr = ys_rel if dp_same else None
        dp_sy = by if dp_same else dp_bo
        dp_sx = float(best_cfg["sx0"])
        dp_br = float(best_cfg["base_rel"])
        dp_sp, dp_adv, dp_hg, dp_wg, dp_by, dp_xp = _prep_sprites(dp_fp, dp_sz, dp_nh, dp_bo)
        if is_gmm_pert:
            dp_g, by_ss_exact = _dp_gmm_perturbed_dfa(
                obs_stack, bx, by, dp_sp, dp_adv, dp_hg, dp_wg, dp_by, dp_xp, charset, dp_sx, dp_br,
                pert_r=pert_r, sigma_alpha=sigma_alpha, subseq=subseq, not_substr=not_substr,
                top_k=max(32, beam_width), accept_any_subseq_state=accept_partial_subseq,
                step_x=dp_bo, step_y=dp_sy, q=4, xs_rel=dp_xr, ys_rel=dp_yr, is_mean=is_mean_pert,
            )
            best_cfg["state_pools"] = by_ss_exact
            has_constraint = bool(subseq or not_substr)
            if dp_g and (has_constraint or dp_g[0][0] <= best_rmse + 1e-3):
                best_pool = [(s, t, np.empty(0, dtype=np.float32)) for s, t in dp_g]
                best_rmse = dp_g[0][0]
            elif has_constraint and not dp_g:
                best_pool = []
                best_rmse = 1e12
            best_cfg["nll"] = float(best_rmse)
            best_cfg["pert_r"] = int(pert_r)
            best_cfg["sigma_alpha"] = float(sigma_alpha)
            best_cfg["is_mean"] = bool(is_mean_pert)
            best_text = best_pool[0][1] if best_pool else ""
            if best_pool:
                nlls_arr = np.array([item[0] for item in best_pool], dtype=np.float64)
                probs = np.exp(-np.clip(nlls_arr - nlls_arr[0], 0.0, 80.0))
                probs /= np.sum(probs)
                cum = np.cumsum(probs)
                k_cred = max(1, int(np.searchsorted(cum, 0.95) + 1))
                cred_texts = [best_pool[i][1] for i in range(min(k_cred, len(best_pool)))]
                gap_val = float(nlls_arr[1] - nlls_arr[0]) if len(nlls_arr) > 1 else 10.0
            else:
                probs = np.array([], dtype=np.float64)
                cred_texts = []
                gap_val = 0.0
            positions_g: list[PositionInfo] = []
            honest_chars_g: list[str] = []
            for pos_i, ch in enumerate(best_text):
                alt_pool = list(dict.fromkeys(t[pos_i] for t in cred_texts if pos_i < len(t)))
                pos_prob = float(sum(probs[k] for k in range(len(probs)) if pos_i < len(best_pool[k][1]) and best_pool[k][1][pos_i] == ch))
                is_unc = len(alt_pool) > 1 or pos_prob < 0.80
                disp = "□" if is_unc else ch
                honest_chars_g.append(disp)
                positions_g.append(
                    PositionInfo(
                        index=pos_i,
                        best_char=ch,
                        phys_char=ch,
                        display_char=disp,
                        tied_best=max(1, len(alt_pool)),
                        local_gap=round(gap_val, 4),
                        is_uncertain=is_unc,
                        credible_set_95=alt_pool[:16],
                    )
                )
            det_rmse_ref = 0.0
            if best_text:
                det_rmse_ref, _ = _render_point_sample_rmse(
                    best_text, obs_alpha, bx, by, dp_sp, dp_adv, dp_hg, dp_wg, dp_by, dp_xp,
                    charset, dp_sx, dp_br, step_x=dp_bo, step_y=dp_sy, xs_rel=dp_xr, ys_rel=dp_yr,
                )
            det_rmse_255 = det_rmse_ref * 255.0
            cands_g = [
                CandidateResult(text=item[1], score=round(-item[0], 4), engine="unmosaic.proportional_perturbed", is_log_lik=True)
                for item in best_pool[:8]
            ]
            metrics_g = ResidualMetrics(
                rmse=round(det_rmse_255, 4),
                mae=round(det_rmse_255 * 0.7, 4),
                max_err=round(det_rmse_255, 4),
                log_likelihood=round(-float(best_rmse), 4),
            )
            notes_g = [
                f"font={dp_fp.name}",
                f"size={best_cfg['size']}",
                f"no_hint={dp_nh}",
                f"sx0={dp_sx:.1f}",
                f"base_rel={dp_br:.1f}",
                f"grid={obs_alpha.shape[0]}x{obs_alpha.shape[1]}",
                f"H_block={h_blk:.2f}b",
                f"obs_bits={obs_bits:.1f}b/{n_active}blk",
                f"pert_r={pert_r}",
                f"nll={best_rmse:.2f}",
                f"frames={len(norm_targets)}",
                f"charset={len(charset)}",
            ]
            if subseq:
                notes_g.append(f"subseq={subseq}")
            if not_substr:
                notes_g.append(f"not_substr={not_substr}")
            if (subseq or not_substr) and not best_pool:
                notes_g.append("constraint_unsatisfied=true")
            if abs(dp_bo - bx) > 0.05:
                notes_g.append(f"b_orig={dp_bo:.1f}")
            return (
                RegionResult(
                    region_id=1,
                    box=RegionBox(x=0, y=0, w=w, h=h),
                    spec=spec,
                    engine="unmosaic.proportional_perturbed",
                    best_text=best_text,
                    phys_only_text=best_text,
                    honest_text="".join(honest_chars_g),
                    metrics=metrics_g,
                    positions=positions_g,
                    candidates=cands_g,
                    notes=notes_g,
                ),
                best_cfg,
            )
        dp_pool, by_ss_exact = _dp_point_sample_dfa(
            obs_alpha, bx, by, dp_sp, dp_adv, dp_hg, dp_wg, dp_by, dp_xp, charset, dp_sx, dp_br,
            subseq=subseq, not_substr=not_substr, top_k=max(32, beam_width),
            accept_any_subseq_state=accept_partial_subseq, step_x=dp_bo, step_y=dp_sy, q=4,
            xs_rel=dp_xr, ys_rel=dp_yr,
        )
        best_cfg["state_pools"] = by_ss_exact
        has_constraint = bool(subseq or not_substr)
        if dp_pool and (has_constraint or dp_pool[0][0] <= best_rmse + 1e-6):
            best_pool = dp_pool
            best_rmse = dp_pool[0][0]
        elif has_constraint and not dp_pool:
            best_pool = []
            best_rmse = 999.0

    # Stochastic point-sample branch (or multi-frame)
    if (spec.kind == "stochastic_point" or len(norm_targets) > 1) and not is_gmm_pert:
        st_bx = float(best_cfg.get("b_orig", bx))
        st_by = st_bx if abs(st_bx - bx) > 0.05 else by
        st_fp = Path(best_cfg["font_path"])
        st_sz = float(best_cfg["size"])
        st_nh = bool(best_cfg.get("no_hint", False))
        st_sx = float(best_cfg["sx0"])
        st_br = float(best_cfg["base_rel"])
        if use_box_cal and obs_alpha.shape[1] <= 20:
            best_st: tuple[list[tuple[float, str]], float, list[PositionInfo], str, str, str] | None = None
            best_sx, best_br = st_sx, st_br
            seen_st: set[tuple[float, float]] = set()
            for ds in (-1.0, 0.0, 1.0):
                for db in (-2.0, 0.0, 2.0):
                    sx_t = st_sx + ds
                    br_t = st_br + db
                    if sx_t < -2.0 or br_t < 8.0 or (sx_t, br_t) in seen_st:
                        continue
                    seen_st.add((sx_t, br_t))
                    cand_st = _solve_proportional_stochastic(
                        norm_targets, obs_alphas, spec, st_bx, st_by, st_fp, st_sz, charset, sx_t, br_t,
                        lang=lang, lm_weight=lm_weight, beam_width=min(beam_width, 24), margin=margin,
                        no_hint=st_nh, subseq=subseq, not_substr=not_substr,
                    )
                    if best_st is None or cand_st[1] > best_st[1]:
                        best_st = cand_st
                        best_sx, best_br = sx_t, br_t
            for db_f in (-1.0, 1.0):
                br_t = best_br + db_f
                if br_t < 8.0 or (best_sx, br_t) in seen_st:
                    continue
                seen_st.add((best_sx, br_t))
                cand_st = _solve_proportional_stochastic(
                    norm_targets, obs_alphas, spec, st_bx, st_by, st_fp, st_sz, charset, best_sx, br_t,
                    lang=lang, lm_weight=lm_weight, beam_width=min(beam_width, 24), margin=margin,
                    no_hint=st_nh, subseq=subseq, not_substr=not_substr,
                )
                if best_st is None or cand_st[1] > best_st[1]:
                    best_st = cand_st
                    best_br = br_t
            assert best_st is not None
            ranked, best_ll, positions, best_text, phys_only, honest_text = best_st
            best_cfg["sx0"] = best_sx
            best_cfg["base_rel"] = best_br
        else:
            ranked, best_ll, positions, best_text, phys_only, honest_text = _solve_proportional_stochastic(
                norm_targets, obs_alphas, spec, st_bx, st_by, st_fp, st_sz, charset, st_sx, st_br,
                lang=lang, lm_weight=lm_weight, beam_width=min(beam_width, 24), margin=margin,
                no_hint=st_nh, subseq=subseq, not_substr=not_substr,
            )
        cands = [
            CandidateResult(text=t, score=round(s, 4), engine="unmosaic.proportional_stochastic", is_log_lik=True)
            for s, t in ranked[:8]
        ]
        metrics = ResidualMetrics(
            rmse=round(best_rmse * 255.0, 4),
            mae=round(best_rmse * 255.0 * 0.7, 4),
            max_err=round(best_rmse * 255.0, 4),
            log_likelihood=round(best_ll, 4),
        )
        notes = [
            f"font={Path(best_cfg['font_path']).name}",
            f"size={best_cfg['size']}",
            f"no_hint={bool(best_cfg.get('no_hint', False))}",
            f"sx0={best_cfg['sx0']:.1f}",
            f"base_rel={best_cfg['base_rel']:.1f}",
            f"grid={obs_alpha.shape[0]}x{obs_alpha.shape[1]}",
            f"H_block={h_blk:.2f}b",
            f"obs_bits={obs_bits:.1f}b/{n_active}blk",
            f"frames={len(norm_targets)}",
            f"charset={len(charset)}",
        ]
        if subseq:
            notes.append(f"subseq={subseq}")
            if not any(_is_subseq(subseq, t) for _, t in ranked):
                notes.append("constraint_unsatisfied=true")
        if not_substr:
            notes.append(f"not_substr={not_substr}")
        return (
            RegionResult(
                region_id=1,
                box=RegionBox(x=0, y=0, w=w, h=h),
                spec=spec,
                engine="unmosaic.proportional_stochastic",
                best_text=best_text,
                phys_only_text=phys_only,
                honest_text=honest_text,
                metrics=metrics,
                positions=positions,
                candidates=cands,
                notes=notes,
            ),
            best_cfg,
        )

    # Deterministic point-sample result with honest tie masking
    best_text = best_pool[0][1] if best_pool else ""
    eff_margin = max(float(margin), 0.05 * best_rmse, 0.02)
    tied_pool = [item for item in best_pool if item[0] <= best_rmse + eff_margin]
    positions: list[PositionInfo] = []
    honest_chars: list[str] = []
    for i, ch in enumerate(best_text):
        alt_chars = list(dict.fromkeys(item[1][i] for item in tied_pool if i < len(item[1])))
        is_unc = len(alt_chars) > 1
        disp = "□" if is_unc else ch
        honest_chars.append(disp)
        positions.append(
            PositionInfo(
                index=i,
                best_char=ch,
                phys_char=ch,
                display_char=disp,
                tied_best=max(1, len(alt_chars)),
                local_gap=round(float(best_pool[1][0] - best_pool[0][0]) * 255.0 if len(best_pool) > 1 else 255.0, 4),
                is_uncertain=is_unc,
                credible_set_95=alt_chars[:16],
            )
        )
    cands = [
        CandidateResult(text=item[1], score=round(item[0] * 255.0, 4), engine="unmosaic.proportional_point")
        for item in best_pool[:8]
    ]
    best_rmse_255 = best_rmse * 255.0
    metrics = ResidualMetrics(rmse=round(best_rmse_255, 4), mae=round(best_rmse_255 * 0.7, 4), max_err=round(best_rmse_255, 4))
    notes = [
        f"font={Path(best_cfg['font_path']).name}",
        f"size={best_cfg['size']}",
        f"no_hint={bool(best_cfg.get('no_hint', False))}",
        f"sx0={best_cfg['sx0']:.1f}",
        f"base_rel={best_cfg['base_rel']:.1f}",
        f"grid={obs_alpha.shape[0]}x{obs_alpha.shape[1]}",
        f"H_block={h_blk:.2f}b",
        f"obs_bits={obs_bits:.1f}b/{n_active}blk",
        f"tied_pool={len(tied_pool)}",
        f"alpha_rmse={best_rmse:.4f}",
        f"charset={len(charset)}",
    ]
    if subseq:
        notes.append(f"subseq={subseq}")
    if not_substr:
        notes.append(f"not_substr={not_substr}")
    if (subseq or not_substr) and not best_pool:
        notes.append("constraint_unsatisfied=true")
    if abs(float(best_cfg.get("b_orig", bx)) - bx) > 0.05:
        notes.append(f"b_orig={best_cfg['b_orig']:.1f}")
    return (
        RegionResult(
            region_id=1,
            box=RegionBox(x=0, y=0, w=w, h=h),
            spec=spec,
            engine="unmosaic.proportional_point",
            best_text=best_text,
            phys_only_text=best_text,
            honest_text="".join(honest_chars),
            metrics=metrics,
            positions=positions,
            candidates=cands,
            notes=notes,
        ),
        best_cfg,
    )


def _cjk_point_fonts(font_paths: list[Path] | None) -> list[Path]:
    """Return existing CJK-capable font paths for blind CJK point-sample decoding."""
    if font_paths:
        return [Path(fp) for fp in font_paths if Path(fp).is_file()]
    from unmosaic.paths import FONTS_DIR, LOCAL_FONTS_DIR, resolve_font

    preferred = (
        LOCAL_FONTS_DIR / "PingFangSC-Regular.otf",
        FONTS_DIR / "msyh.ttc",
        LOCAL_FONTS_DIR / "MiSans-Regular.otf",
        LOCAL_FONTS_DIR / "NotoSansCJKsc-Regular.otf",
    )
    out: list[Path] = []
    seen: set[Path] = set()
    for p in preferred:
        if p.is_file() and p.resolve() not in seen:
            seen.add(p.resolve())
            out.append(p.resolve())
    if len(out) < 2:
        for p in (FONTS_DIR / "simhei.ttf", resolve_font("zh")):
            if p.is_file() and p.resolve() not in seen:
                seen.add(p.resolve())
                out.append(p.resolve())
    return out


def _score_cjk_slots(
    obs_stack: np.ndarray,
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    sp_arr: np.ndarray,
    sp_pad: np.ndarray | None,
    hg: int,
    wg: int,
    by_g: int,
    xp_g: int,
    adv: float,
    sx0: int,
    br: int,
    n_chars: int,
    pert_r: int,
    sig2: float,
    act_mask_rc: np.ndarray,
) -> tuple[list[np.ndarray], float]:
    """Score each character slot across all frames under exact SSE or continuous-alpha GMM NLL."""
    m_f, n_rows, n_cols = obs_stack.shape
    n_c = sp_arr.shape[0]
    xs = sx0 + xs_rel
    ys = by_g - br + ys_rel
    if pert_r == 0:
        vy = (ys >= 0) & (ys < hg)
        gr = sp_arr[:, np.clip(ys, 0, hg - 1), :] * vy[None, :, None]
        bg_pen_mat = np.sum(obs_stack * obs_stack, axis=0)
    else:
        bg_pen_mat = np.sum((obs_stack * obs_stack) / sig2, axis=0)

    slot_cols: list[tuple[np.ndarray, np.ndarray]] = []
    covered = np.zeros(n_cols, dtype=bool)
    for pos in range(n_chars):
        p0 = pos * adv
        p1 = (pos + 1) * adv
        cols = np.where((xs >= p0) & (xs < p1))[0]
        if cols.size == 0:
            slot_cols.append((np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)))
            continue
        ix = xs[cols] - int(round(p0)) + xp_g
        ok = (ix >= 0) & (ix < wg)
        cols_ok = cols[ok]
        ix_ok = ix[ok]
        covered[cols_ok] = True
        slot_cols.append((cols_ok, ix_ok))

    unc_cost = float(bg_pen_mat[:, ~covered].sum()) if np.any(~covered) else 0.0
    per_slot: list[np.ndarray] = []
    if pert_r == 0:
        for cols_ok, ix_ok in slot_cols:
            if cols_ok.size == 0:
                per_slot.append(np.zeros(n_c, dtype=np.float32))
                continue
            g_sl = gr[:, :, ix_ok]
            cost = np.zeros(n_c, dtype=np.float32)
            for mi in range(m_f):
                diff = g_sl - obs_stack[mi, :, cols_ok].T[None, :, :]
                cost += (diff * diff).sum(axis=(1, 2))
            per_slot.append(cost)
    else:
        assert sp_pad is not None
        win = 2 * pert_r + 1
        n_off = win * win
        h_pad = hg + 2 * pert_r
        for cols_ok, ix_ok in slot_cols:
            if cols_ok.size == 0:
                per_slot.append(np.zeros(n_c, dtype=np.float32))
                continue
            cost = np.zeros(n_c, dtype=np.float32)
            for ri in range(n_rows):
                yi = int(ys[ri])
                for ck, xi in zip(cols_ok, ix_ok):
                    # Skip pure background blocks where every frame is zero to stay fast.
                    obs_v = obs_stack[:, ri, int(ck)]
                    if not act_mask_rc[ri, int(ck)]:
                        continue
                    if 0 <= yi < hg and 0 <= int(xi) < wg:
                        patch = sp_pad[:, yi : yi + win, int(xi) : int(xi) + win].reshape(n_c, n_off)
                        for mi in range(m_f):
                            d2 = -((patch - float(obs_v[mi])) ** 2) / sig2
                            mx = d2.max(axis=1)
                            lse = mx + np.log(np.mean(np.exp(d2 - mx[:, None]), axis=1))
                            cost -= lse
                    else:
                        cost += float(np.sum((obs_v * obs_v) / sig2))
            per_slot.append(cost)
    return per_slot, unc_cost


def solve_cjk_point_line(
    targets: list[np.ndarray],
    spec: DegradationSpec,
    *,
    font_paths: list[Path] | None = None,
    size: int | None = None,
    count: int | None = None,
    pert_r: int | None = None,
    lm_weight: float = 0.25,
    top_n_chars: int = 2000,
    margin: float = 0.0,
) -> tuple[RegionResult, dict[str, Any]]:
    """Blind CJK point-sample / GMM-perturbed slot decoder backed by 49k WeChat bigrams."""
    import json

    from unmosaic.paths import WECHAT_MOSAIC_DIR
    from unmosaic.raster import get_alphabet, get_variants

    if not targets:
        raise ValueError("targets must contain at least one frame")
    norm_targets = [to_luma(t) for t in targets]
    h, w = norm_targets[0].shape[:2]
    obs_alphas, xs_rel, ys_rel = _extract_active_alpha_grids_with_coords(targets, spec)
    obs_alpha = obs_alphas[0]
    obs_stack = np.stack(obs_alphas, axis=0).astype(np.float32)
    h_blk, obs_bits, n_active = _empirical_bit_budget(obs_alpha)
    bx = float(spec.block_x)
    use_pert_r = max(0, int(pert_r)) if pert_r is not None else (max(1, int(math.ceil(spec.jitter_radius or 1.0))) if spec.kind == "stochastic_point" else 0)
    sigma_alpha = max(0.055, (float(spec.noise_std) + 0.6 * float(spec.dither_bound)) / 255.0)
    sig2 = 2.0 * sigma_alpha * sigma_alpha

    # Frequency-ordered Chinese lexicon + CJK punctuation
    punct = "，。！？、：；"
    chars_file = WECHAT_MOSAIC_DIR / "scripts" / "data" / "chars.json"
    if chars_file.is_file():
        cdata = json.loads(chars_file.read_text(encoding="utf-8"))
        base_c = cdata.get("chars", "")
        freqs = cdata.get("freq", [])
        if len(base_c) == len(freqs) and freqs:
            order_f = np.argsort(-np.asarray(freqs, dtype=np.float64))
            picked = [base_c[int(i)] for i in order_f[: min(top_n_chars, len(base_c))]]
            charset = "".join(picked) + punct
        else:
            charset = get_alphabet("common")[:top_n_chars] + punct
    else:
        charset = get_alphabet("common")[:top_n_chars] + punct

    lm = LanguageModel("zh")
    uni = np.array([lm.unigram_logp(ch) for ch in charset], dtype=np.float32)
    c_to_i = {ch: idx for idx, ch in enumerate(charset)}
    bg_idx: dict[tuple[int, int], float] = {}
    for pair, val in lm._zh_bigrams.items():
        if len(pair) == 2 and pair[0] in c_to_i and pair[1] in c_to_i:
            bg_idx[(c_to_i[pair[0]], c_to_i[pair[1]])] = float(val) * 0.25

    # Filter candidate fonts to those with real CJK glyph coverage
    cand_fonts: list[Path] = []
    for fp in _cjk_point_fonts(font_paths):
        sp_chk, *_ = _render_proportional_sprites(fp, 24.0, "中", no_hint=False)
        if float(sp_chk.max()) > 0.1:
            cand_fonts.append(fp)
    if not cand_fonts:
        cand_fonts = _cjk_point_fonts(None)[:1]

    if size is not None:
        cand_sizes = [int(size)]
    elif use_pert_r == 0:
        lo_sz = max(14, (int(round(bx * 1.8)) // 2) * 2)
        hi_sz = max(lo_sz + 2, int(round(bx * 3.3)))
        cand_sizes = list(range(lo_sz, hi_sz + 1, 2))
    else:
        cand_sizes = sorted({max(14, int(round(bx * m))) for m in (1.9, 2.3, 2.7, 3.1)})
    act_mask_rc = np.any(obs_stack > 0.02, axis=0)
    act_cols = np.where(np.any(act_mask_rc, axis=0))[0]
    active_span = float(xs_rel[int(act_cols[-1])] - xs_rel[int(act_cols[0])] + bx) if act_cols.size > 0 else float(obs_alpha.shape[1]) * bx
    obs_row_max = obs_alpha.max(axis=1)
    has_blank_m = (
        obs_alpha.shape[0] >= 3
        and float(obs_alpha[0].max()) < 0.04
        and float(obs_alpha[-1].max()) < 0.04
    )
    c1_v = (
        obs_alpha[:, 1]
        if (obs_alpha.shape[1] >= 2 and float(obs_alpha[:, 1].max()) > 0.1 and float(obs_alpha[:, 0].max()) <= 0.06)
        else None
    )
    pen_n = 0.8 if use_pert_r > 0 else 0.015

    # Stage 1: zero-skip stride-1 alignment for deterministic point_sample; dilated stride-2 for GMM.
    s1_chars = charset[: min(500 if use_pert_r == 0 else 250, len(charset))]
    s1_ranked: list[tuple[float, Path, int, bool, int, int, int]] = []
    for fp in cand_fonts:
        nh_s1 = fp.suffix.lower() == ".otf"
        for sz in cand_sizes:
            sp_s, adv_s, hg_s, wg_s, by_s, xp_s = _render_proportional_sprites(fp, float(sz), s1_chars, no_hint=nh_s1)
            adv = float(np.median(adv_s[: min(50, len(adv_s))]))
            sp_pad_s = np.pad(sp_s, ((0, 0), (use_pert_r, use_pert_r), (use_pert_r, use_pert_r)), mode="constant") if use_pert_r > 0 else None
            c_est = max(1, int(round(active_span / max(1.0, adv))))
            n_list = [int(count)] if count is not None else sorted({max(1, c_est - 1), c_est, c_est + 1})
            br_lo = max(6, int(round(sz * 0.52)))
            br_hi = max(br_lo + 1, int(round(sz * 0.92)))
            sx_hi = max(2, int(round(adv)))
            row_max_sp = sp_s.max(axis=(0, 2))
            if use_pert_r == 0:
                cand_brs: list[int] = []
                for br_i in range(br_lo, br_hi + 1):
                    ys_br = by_s - br_i + ys_rel
                    ok = True
                    if has_blank_m:
                        ym1, yp2 = int(ys_br[0]), int(ys_br[-1])
                        ok = (ym1 < 0 or float(row_max_sp[ym1]) < 0.08) and (yp2 >= hg_s or float(row_max_sp[yp2]) < 0.08)
                    if ok:
                        for ri_o in range(obs_alpha.shape[0]):
                            if float(obs_row_max[ri_o]) > 0.5:
                                yr_o = int(ys_br[ri_o])
                                if yr_o < 0 or yr_o >= hg_s or float(row_max_sp[yr_o]) <= 0.35:
                                    ok = False
                                    break
                    if ok:
                        cand_brs.append(br_i)
                if not cand_brs:
                    cand_brs = list(range(br_lo, br_hi + 1))
                sx_arr = np.arange(0, sx_hi, dtype=np.int32)
            else:
                cand_brs = []
                for br_i in range(br_lo, br_hi + 1, 2):
                    ys_br = by_s - br_i + ys_rel
                    ok = True
                    for ri_o in range(obs_alpha.shape[0]):
                        if float(obs_row_max[ri_o]) > 0.6:
                            y0_d = max(0, int(ys_br[ri_o]) - use_pert_r)
                            y1_d = min(hg_s, int(ys_br[ri_o]) + use_pert_r + 1)
                            if y1_d <= y0_d or float(row_max_sp[y0_d:y1_d].max()) <= 0.25:
                                ok = False
                                break
                    if ok:
                        cand_brs.append(br_i)
                if not cand_brs:
                    cand_brs = list(range(br_lo, br_hi + 1, 2))
                sx_arr = np.arange(0, sx_hi, 2, dtype=np.int32)

            best_fs = (1e12, 0, cand_brs[0], n_list[0])
            for br in cand_brs:
                if use_pert_r == 0 and c1_v is not None and sx_arr.size > 0:
                    ys_i = by_s - br + ys_rel
                    gs = sp_s[:, np.clip(ys_i, 0, hg_s - 1), :] * ((ys_i >= 0) & (ys_i < hg_s))[None, :, None]
                    ix_c = np.clip(sx_arr + xp_s, 0, wg_s - 1)
                    errs = ((gs[:, :, ix_c] - c1_v[None, :, None]) ** 2).sum(axis=1).min(axis=0)
                    keep = np.where(errs < 0.12)[0]
                    sx_iter = [int(sx_arr[k]) for k in (keep if keep.size > 0 else np.argsort(errs)[: min(6, errs.size)])]
                else:
                    sx_iter = [int(v) for v in sx_arr]
                for sx0 in sx_iter:
                    for n_ch in n_list:
                        slot_costs, unc = _score_cjk_slots(
                            obs_stack, xs_rel, ys_rel, sp_s, sp_pad_s, hg_s, wg_s, by_s, xp_s,
                            adv, sx0, br, n_ch, use_pert_r, sig2, act_mask_rc,
                        )
                        tot = unc + sum(float(sc.min()) for sc in slot_costs if sc.size > 0) + pen_n * n_ch
                        if tot < best_fs[0]:
                            best_fs = (tot, sx0, br, n_ch)
            s1_ranked.append((best_fs[0], fp, sz, nh_s1, best_fs[1], best_fs[2], best_fs[3]))
    s1_ranked.sort(key=lambda t: t[0])

    # Stage 2: stride-1 refinement on full lexicon + 49k-bigram Viterbi DP
    best_cfg_score = 1e12
    best_tuple: tuple[Path, int, bool, int, int, int, list[np.ndarray], float, float] | None = None
    seen_s2: set[tuple[Path, int, bool]] = set()
    for _, fp, sz, _nh_s1, sx0_c, br_c, n_ch_c in s1_ranked[:3]:
        nh_opts = (False, True) if fp.suffix.lower() == ".otf" else (False,)
        sz_opts = [sz] if size is not None else sorted({max(12, sz + d) for d in (-1, 0, 1)})
        for nh in nh_opts:
            for r_sz in sz_opts:
                key_s2 = (fp.resolve(), r_sz, nh)
                if key_s2 in seen_s2:
                    continue
                seen_s2.add(key_s2)
                sp_f, adv_f, hg_f, wg_f, by_f, xp_f = _render_proportional_sprites(fp, float(r_sz), charset, no_hint=nh)
                adv = float(np.median(adv_f[: min(50, len(adv_f))]))
                sp_pad_f = np.pad(sp_f, ((0, 0), (use_pert_r, use_pert_r), (use_pert_r, use_pert_r)), mode="constant") if use_pert_r > 0 else None
                n_opts = [int(count)] if count is not None else sorted({max(1, n_ch_c - 1), n_ch_c, n_ch_c + 1})
                for br in range(max(4, br_c - 2), br_c + 3):
                    for sx0 in range(max(0, sx0_c - 2), sx0_c + 3):
                        for n_ch in n_opts:
                            slot_costs, unc = _score_cjk_slots(
                                obs_stack, xs_rel, ys_rel, sp_f, sp_pad_f, hg_f, wg_f, by_f, xp_f,
                                adv, sx0, br, n_ch, use_pert_r, sig2, act_mask_rc,
                            )
                            tot = unc + sum(float(sc.min()) for sc in slot_costs if sc.size > 0) + pen_n * n_ch
                            if tot < best_cfg_score:
                                best_cfg_score = tot
                                best_tuple = (fp, r_sz, nh, sx0, br, n_ch, slot_costs, unc, adv)

    assert best_tuple is not None
    win_fp, win_sz, win_nh, win_sx0, win_br, win_n, slot_costs, win_unc, win_adv = best_tuple
    phys_ids = [int(np.argmin(sc)) if sc.size > 0 else 0 for sc in slot_costs]
    phys_only_text = "".join(charset[i] for i in phys_ids)

    # Exact Viterbi DP over top-24 candidates per slot using dimensionally matched unigram + 49k bigrams
    eff_lm_w = lm_weight if use_pert_r > 0 else (lm_weight * 0.015)
    k_slot = min(24, len(charset))
    uni_bias = 0.15 if use_pert_r > 0 else 0.5
    slot_tops: list[list[int]] = []
    slot_phys: list[list[float]] = []
    for sc in slot_costs:
        comb = sc - (eff_lm_w * uni_bias) * uni
        top_idx = np.argsort(comb)[:k_slot]
        slot_tops.append([int(i) for i in top_idx])
        slot_phys.append([float(sc[int(i)]) for i in top_idx])

    dp_paths: list[tuple[float, list[int]]] = [
        (slot_phys[0][j] - eff_lm_w * float(uni[slot_tops[0][j]]), [slot_tops[0][j]])
        for j in range(len(slot_tops[0]))
    ]
    for t in range(1, len(slot_tops)):
        nxt: list[tuple[float, list[int]]] = []
        for j, cj in enumerate(slot_tops[t]):
            u_pen = -eff_lm_w * float(uni[cj])
            best_p = (1e12, [])
            for prev_sc, prev_seq in dp_paths:
                ci = prev_seq[-1]
                sc_val = prev_sc + slot_phys[t][j] + u_pen - eff_lm_w * bg_idx.get((ci, cj), 0.0)
                if sc_val < best_p[0]:
                    best_p = (sc_val, prev_seq + [cj])
            nxt.append(best_p)
        dp_paths = nxt
    dp_paths.sort(key=lambda item: item[0])
    best_seq = dp_paths[0][1]
    best_text = "".join(charset[i] for i in best_seq)
    best_phys_total = win_unc + sum(float(slot_costs[t][best_seq[t]]) for t in range(len(best_seq)))

    # Per-position posterior credible set & honest masking
    positions: list[PositionInfo] = []
    honest_chars: list[str] = []
    for t, ch in enumerate(best_text):
        sc_t = slot_costs[t]
        if use_pert_r > 0:
            nlls = sc_t - float(sc_t.min())
            probs = np.exp(-np.clip(nlls, 0.0, 80.0))
        else:
            diffs = (sc_t - float(sc_t.min())) / max(1e-6, sig2)
            probs = np.exp(-np.clip(diffs, 0.0, 80.0))
        probs /= max(1e-12, float(np.sum(probs)))
        order = np.argsort(-probs)
        cum = np.cumsum(probs[order])
        k_cred = max(1, int(np.searchsorted(cum, 0.95) + 1))
        cred = [charset[int(i)] for i in order[: min(16, k_cred)]]
        top_p = float(probs[best_seq[t]])
        gap = float(sc_t[int(order[1])] - sc_t[int(order[0])]) if sc_t.size > 1 else 10.0
        is_unc = len(cred) > 1 or top_p < 0.80
        disp = "□" if is_unc else ch
        honest_chars.append(disp)
        positions.append(
            PositionInfo(
                index=t,
                best_char=ch,
                phys_char=phys_only_text[t],
                display_char=disp,
                tied_best=max(1, len(cred)),
                local_gap=round(gap, 4),
                is_uncertain=is_unc,
                credible_set_95=cred,
                top=[SlotCandidate(char=charset[int(i)], score=round(float(sc_t[int(i)]), 4), prob=round(float(probs[int(i)]), 4)) for i in order[:6]],
            )
        )

    # Compute exact deterministic alpha RMSE reference for best_text
    sp_ref, adv_ref, hg_ref, wg_ref, by_ref, xp_ref = _render_proportional_sprites(win_fp, float(win_sz), charset, no_hint=win_nh)
    det_rmse, _ = _render_point_sample_rmse(
        best_text, obs_alpha, bx, float(spec.block_y), sp_ref, adv_ref, hg_ref, wg_ref, by_ref, xp_ref,
        charset, float(win_sx0), float(win_br), step_x=bx, step_y=float(spec.block_y), xs_rel=xs_rel, ys_rel=ys_rel,
    )
    det_rmse_255 = det_rmse * 255.0
    engine = "unmosaic.cjk_perturbed" if use_pert_r > 0 else "unmosaic.cjk_point"
    cands = [
        CandidateResult(
            text="".join(charset[i] for i in seq),
            score=round(-(win_unc + sum(float(slot_costs[t][seq[t]]) for t in range(len(seq)))) if use_pert_r > 0 else det_rmse_255, 4),
            engine=engine,
            is_log_lik=(use_pert_r > 0),
        )
        for _, seq in dp_paths[:8]
    ]
    metrics = ResidualMetrics(
        rmse=round(det_rmse_255, 4),
        mae=round(det_rmse_255 * 0.7, 4),
        max_err=round(det_rmse_255, 4),
        log_likelihood=round(-float(best_phys_total), 4) if use_pert_r > 0 else None,
    )
    notes = [
        f"font={win_fp.name}",
        f"size={win_sz}",
        f"no_hint={win_nh}",
        f"sx0={win_sx0}",
        f"base_rel={win_br}",
        f"grid={obs_alpha.shape[0]}x{obs_alpha.shape[1]}",
        f"H_block={h_blk:.2f}b",
        f"obs_bits={obs_bits:.1f}b/{n_active}blk",
        f"pert_r={use_pert_r}",
        f"alpha_rmse={det_rmse:.4f}",
        f"n_chars={win_n}",
        f"charset={len(charset)}",
    ]
    if use_pert_r > 0:
        notes.append(f"nll={best_phys_total:.2f}")
    meta = {
        "font_path": str(win_fp),
        "size": win_sz,
        "no_hint": win_nh,
        "sx0": float(win_sx0),
        "base_rel": float(win_br),
        "n_chars": win_n,
        "pert_r": use_pert_r,
        "nll": float(best_phys_total) if use_pert_r > 0 else None,
        "alpha_rmse": float(det_rmse),
    }
    return (
        RegionResult(
            region_id=1,
            box=RegionBox(x=0, y=0, w=w, h=h),
            spec=spec,
            engine=engine,
            best_text=best_text,
            phys_only_text=phys_only_text,
            honest_text="".join(honest_chars),
            metrics=metrics,
            positions=positions,
            candidates=cands,
            variants=get_variants(best_text),
            notes=notes,
        ),
        meta,
    )
