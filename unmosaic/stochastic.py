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


def _extract_active_alpha_grids(
    arrs: list[np.ndarray],
    spec: DegradationSpec,
) -> list[np.ndarray]:
    """Sample all frames on the exact same float grid and crop to the union active ink bbox."""
    h, w = arrs[0].shape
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
        return [np.zeros((1, 1), dtype=np.float32) for _ in arrs]

    denom = float(spec.bg - spec.fg)
    if abs(denom) < 1.0:
        denom = 255.0
    fulls: list[np.ndarray] = []
    union_active = np.zeros((len(ys_c), len(xs_c)), dtype=bool)
    for arr in arrs:
        full = np.zeros((len(ys_c), len(xs_c)), dtype=np.float32)
        for ri, yc in enumerate(ys_c):
            yi = int(round(yc))
            y0, y1 = max(0, yi - 2), min(h, yi + 3)
            for ki, xc in enumerate(xs_c):
                xi = int(round(xc))
                x0, x1 = max(0, xi - 2), min(w, xi + 3)
                v = float(arr[y0:y1, x0:x1].mean())
                full[ri, ki] = float(np.clip((float(spec.bg) - v) / denom, 0.0, 1.0))
        union_active |= full > 0.06
        fulls.append(full)

    if not np.any(union_active):
        return fulls
    ar, ac = np.where(union_active)
    r0 = max(0, int(ar.min()) - 1)
    r1 = min(len(ys_c), int(ar.max()) + 2)
    c0 = max(0, int(ac.min()) - 1)
    c1 = min(len(xs_c), int(ac.max()) + 2)
    return [f[r0:r1, c0:c1] for f in fulls]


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
    # Align r=1 (first inked row, since r=0 is blank margin row) with y = base_y - base_rel using bilinear vertical interp
    ys_f = base_y - base_rel + (np.arange(n_rows, dtype=np.float32) - 1.0) * by
    y0 = np.floor(ys_f).astype(np.int32)
    fy = (ys_f - y0).astype(np.float32)
    s0 = sprites[:, np.clip(y0, 0, h_g - 1), :] * ((y0 >= 0) & (y0 < h_g))[None, :, None]
    s1 = sprites[:, np.clip(y0 + 1, 0, h_g - 1), :] * ((y0 + 1 >= 0) & (y0 + 1 < h_g))[None, :, None]
    g_rows = s0 * (1.0 - fy)[None, :, None] + s1 * fy[None, :, None]  # (N, R, W_g)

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
                if additive:
                    sl[:, :, cols] = np.minimum(1.0, sl[:, :, cols] + patch)
                else:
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
) -> tuple[float, np.ndarray]:
    """Exact full-string bilinear point-sample render and RMSE using float glyph advances."""
    n_rows, n_cols = obs_alpha.shape
    xs = sx0 + (np.arange(n_cols, dtype=np.float32) - 1.0) * bx
    ys_f = base_y - base_rel + (np.arange(n_rows, dtype=np.float32) - 1.0) * by
    y0 = np.floor(ys_f).astype(np.int32)
    fy = (ys_f - y0).astype(np.float32)
    s0 = sprites[:, np.clip(y0, 0, h_g - 1), :] * ((y0 >= 0) & (y0 < h_g))[None, :, None]
    s1 = sprites[:, np.clip(y0 + 1, 0, h_g - 1), :] * ((y0 + 1 >= 0) & (y0 + 1 < h_g))[None, :, None]
    g_rows = s0 * (1.0 - fy)[None, :, None] + s1 * fy[None, :, None]

    pred = np.zeros_like(obs_alpha, dtype=np.float32)
    pen = 0.0
    cmap = {ch: i for i, ch in enumerate(charset)}
    for ch in text:
        ci = cmap[ch]
        xf = xs - pen + x_pad
        x0 = np.floor(xf).astype(np.int32)
        fx = (xf - x0).astype(np.float32)
        ok = (x0 >= 0) & (x0 + 1 < w_g)
        if np.any(ok):
            cols = np.where(ok)[0]
            x0c = x0[cols]
            fxc = fx[cols]
            p_c = g_rows[ci, :, x0c] * (1.0 - fxc)[:, None] + g_rows[ci, :, x0c + 1] * fxc[:, None]
            pred[:, cols] = np.maximum(pred[:, cols], p_c.T)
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
) -> tuple[list[tuple[float, str, np.ndarray]], dict[int, list[tuple[float, str]]]]:
    """Bucketed exact-float-pen DFA DP for proportional point-sample decoding."""
    n_rows, n_cols = obs_alpha.shape
    n_c = len(charset)
    mean_adv = float(np.mean(advances))
    xs = sx0 + (np.arange(n_cols, dtype=np.float32) - 1.0) * bx
    ys_f = base_y - base_rel + (np.arange(n_rows, dtype=np.float32) - 1.0) * by
    y0 = np.floor(ys_f).astype(np.int32)
    fy = (ys_f - y0).astype(np.float32)
    s0 = sprites[:, np.clip(y0, 0, h_g - 1), :] * ((y0 >= 0) & (y0 < h_g))[None, :, None]
    s1 = sprites[:, np.clip(y0 + 1, 0, h_g - 1), :] * ((y0 + 1 >= 0) & (y0 + 1 < h_g))[None, :, None]
    g_rows = s0 * (1.0 - fy)[None, :, None] + s1 * fy[None, :, None]
    g_pad = np.concatenate([g_rows, np.zeros((n_c, n_rows, 1), dtype=np.float32)], axis=2)

    n_sub = len(subseq)
    n_forb = len(not_substr)
    nf = max(1, n_forb)
    kmp = _kmp_table(not_substr, charset)

    zero_col_err = (obs_alpha ** 2).sum(axis=0)
    cum_zero = np.concatenate([[0.0], np.cumsum(zero_col_err)])
    k_start = int(np.searchsorted(xs, 0.0))
    init_err = float(cum_zero[k_start])
    max_x = float(xs[-1] + bx)
    min_end = max(0.5 * mean_adv, float(xs[-2] - 2.0))
    max_b = int(math.ceil(max_x * 2.0)) + 20

    buckets: list[dict[int, tuple[float, float, str]]] = [{} for _ in range(max_b + 1)]
    buckets[0][0] = (init_err, 0.0, "")
    by_ss_raw: dict[int, list[tuple[float, str]]] = {s: [] for s in range(n_sub + 1)}

    for b in range(max_b):
        st_map = buckets[b]
        if not st_map:
            continue
        min_b_sse = min(v[0] for v in st_map.values())
        pen_cache: dict[float, list[float]] = {}
        prune_active = len(st_map) > 1
        for st, (sse, pen, txt) in st_map.items():
            if prune_active and sse > min_b_sse + 2.5:
                continue
            ss = st // nf
            ks = st % nf
            if pen >= min_end:
                k_end = int(np.searchsorted(xs, pen))
                tot = sse + float(cum_zero[n_cols] - cum_zero[k_end])
                by_ss_raw[ss].append((tot, txt))
            if pen >= max_x:
                continue
            pk = round(pen, 2)
            costs = pen_cache.get(pk)
            if costs is None:
                k0 = int(np.searchsorted(xs, pen))
                costs = []
                for ci in range(n_c):
                    k1 = int(np.searchsorted(xs, pen + float(advances[ci])))
                    if k1 <= k0:
                        costs.append(0.0)
                    else:
                        xf = xs[k0:k1] - pen + x_pad
                        x0 = np.floor(xf).astype(np.int32)
                        fx = (xf - x0).astype(np.float32)
                        x0c = np.where((x0 >= 0) & (x0 < w_g), x0, w_g)
                        x1c = np.where((x0 + 1 >= 0) & (x0 + 1 < w_g), x0 + 1, w_g)
                        pred = g_pad[ci, :, x0c] * (1.0 - fx)[:, None] + g_pad[ci, :, x1c] * fx[:, None]
                        diff = pred.T - obs_alpha[:, k0:k1]
                        costs.append(float((diff * diff).sum()))
                pen_cache[pk] = costs
            for ci, ch in enumerate(charset):
                if n_forb > 0:
                    nks = kmp[ks][ci]
                    if nks == n_forb:
                        continue
                else:
                    nks = 0
                nss = ss + 1 if (n_sub > 0 and ss < n_sub and ch == subseq[ss]) else ss
                nst = nss * nf + nks
                np_x = pen + float(advances[ci])
                nb = int(round(np_x * 2.0))
                if nb > max_b:
                    continue
                nsse = sse + costs[ci]
                prev = buckets[nb].get(nst)
                if prev is None or nsse < prev[0]:
                    buckets[nb][nst] = (nsse, np_x, txt + ch)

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
                txt, obs_alpha, bx, by, sprites, advances, h_g, w_g, base_y, x_pad, charset, sx0, base_rel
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


def _default_proportional_fonts() -> list[Path]:
    from unmosaic.paths import FONTS_DIR, resolve_font

    cands: list[Path] = []
    for fn in ("MiSans-Regular.otf", "msyh.ttc", "arial.ttf", "segoeui.ttf", "consola.ttf"):
        fp = FONTS_DIR / fn
        if fp.is_file():
            cands.append(fp)
    if not cands:
        cands.append(resolve_font("zh"))
        cands.append(resolve_font("en"))
    return cands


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
    cell_boxes: list[tuple[int, int, int, int]] = []
    for r in range(n_rows):
        y0 = max(0, int(round(r * by)))
        y1 = min(can_h, max(y0 + 1, int(round((r + 1) * by))))
        for c in range(n_cols):
            xc = float(pad_l) + (c - 1) * bx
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
    beams: list[tuple[float, str, float, np.ndarray]] = [(0.0, "", 0.0, np.full((can_h, can_w), 255.0, dtype=np.float32))]
    finished: list[tuple[float, str]] = []

    for _step in range(est_steps):
        if not beams:
            break
        b_cnt = len(beams)
        cand_imgs = np.empty((b_cnt * n_c, can_h, can_w), dtype=np.float32)
        cand_meta: list[tuple[str, float, int]] = []
        max_col = 2
        for bi, (_, s_prev, pen_x, base_can) in enumerate(beams):
            for ci, ch in enumerate(charset):
                idx = bi * n_c + ci
                cand_imgs[idx] = base_can
                gx = int(round(x_org + pen_x - x_pad))
                s0 = max(0, -gx)
                d0 = max(0, gx)
                cw = min(w_g - s0, can_w - d0)
                if sh > 0 and cw > 0:
                    cand_imgs[idx, dy0 : dy0 + sh, d0 : d0 + cw] = np.minimum(
                        cand_imgs[idx, dy0 : dy0 + sh, d0 : d0 + cw],
                        sprite_ink[ci, :, s0 : s0 + cw],
                    )
                new_pen = pen_x + float(advances[ci])
                c_done = min(n_cols, max(2, int(math.floor((new_pen + 1.0 - sx0) / bx + 0.5)) + 1))
                cand_meta.append((s_prev + ch, new_pen, c_done))
                if c_done > max_col:
                    max_col = c_done

        ll_brc = _score_canvases_per_block(cand_imgs, active_cols=max_col)
        excess_brc = ll_brc - ref_ll[None, :, : ll_brc.shape[2]]
        scored: list[tuple[float, int]] = []
        for idx, (s_cand, p_cand, c_done) in enumerate(cand_meta):
            if not_substr and not_substr in s_cand:
                continue
            norm_ll = float(excess_brc[idx, :, :c_done].sum()) / float(max(1, c_done - 1) * n_rows)
            lm_term = (lm_weight * lm.score_sequence(s_cand) / float(max(1, len(s_cand) * n_rows))) if lm is not None else 0.0
            sub_bonus = 0.02 * float(_subseq_progress(subseq, s_cand)) if subseq else 0.0
            obj = norm_ll + lm_term + sub_bonus
            scored.append((obj, idx))
        scored.sort(key=lambda t: t[0], reverse=True)

        next_beams: list[tuple[float, str, float, np.ndarray]] = []
        for obj, idx in scored[:beam_width]:
            s_cand, p_cand, _c_done = cand_meta[idx]
            if min_pen <= p_cand <= max_pen:
                finished.append((obj, s_cand))
            if p_cand < max_pen:
                next_beams.append((obj, s_cand, p_cand, cand_imgs[idx]))
        beams = next_beams

    if not finished:
        finished = [(obj, s) for obj, s, _, _ in beams if not (not_substr and not_substr in s)]
    if not finished:
        finished = [(obj, s) for obj, s, _, _ in beams]
    # Exact full-grid rescore on unique surviving candidates
    uniq_texts = list(dict.fromkeys(s for _, s in sorted(finished, key=lambda t: t[0], reverse=True)[: max(16, beam_width)]))
    if subseq:
        sub_matches = [s for s in uniq_texts if _is_subseq(subseq, s)]
        if sub_matches:
            uniq_texts = sub_matches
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
        is_unc = len(alt_pool) > 1 or float(probs[0]) < 0.80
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
    h, w = norm_targets[0].shape
    obs_alphas = _extract_active_alpha_grids(norm_targets, spec)
    obs_alpha = obs_alphas[0]
    h_blk, obs_bits, n_active = _empirical_bit_budget(obs_alpha)
    bx, by = float(spec.block_x), float(spec.block_y)

    use_box_cal = spec.kind == "stochastic_point" and len(obs_alphas) > 1
    # Calibrate deterministic alignment against the frame average when M > 1 (converges to block mean)
    cal_alpha = np.mean(obs_alphas, axis=0) if len(obs_alphas) > 1 else obs_alpha
    coarse_bw = min(beam_width, 20) if obs_alpha.shape[1] > 16 else min(beam_width, 28)

    # Build candidate (font_path, size, no_hint, sx_grid, br_grid) configurations
    cfg_specs: list[tuple[Path, float, bool, list[float], list[float] | None]] = []
    if calibration is not None and calibration.get("top_cals"):
        for tc in calibration["top_cals"][:3]:
            fp_tc = Path(tc["font_path"])
            sz_tc = float(tc["size"])
            nh_tc = bool(tc.get("no_hint", fp_tc.suffix.lower() == ".otf"))
            sx_tc = float(tc["sx0"])
            sx_g = [round(sx_tc + d, 1) for d in (-2.0, -1.0, 0.0, 1.0, 2.0) if sx_tc + d >= -2.0]
            cfg_specs.append((fp_tc, sz_tc, nh_tc, sx_g, None))
    elif calibration is not None:
        fp_c = Path(calibration["font_path"])
        sz_c = float(calibration["size"])
        nh_c = bool(calibration.get("no_hint", fp_c.suffix.lower() == ".otf"))
        sx_c = float(calibration["sx0"])
        sx_g = [round(sx_c + d, 1) for d in (-2.0, -1.0, 0.0, 1.0, 2.0) if sx_c + d >= -2.0]
        br_c = calibration.get("base_rel")
        br_g = None if (br_c is None or calibration.get("free_baseline")) else [round(float(br_c) + d, 1) for d in (-2.0, -1.0, 0.0, 1.0, 2.0)]
        cfg_specs.append((fp_c, sz_c, nh_c, sx_g, br_g))
    else:
        cand_fonts = list(font_paths) if font_paths else _default_proportional_fonts()
        if size is not None:
            cand_sizes: list[float] = [float(size)]
        elif sizes is not None:
            cand_sizes = [float(s) for s in sizes]
        else:
            cand_sizes = [38.0, 40.0, 42.0, 44.0, 46.0]
        sx_step = 2
        if use_box_cal:
            sx_g = [float(v) for v in range(0, max(2, int(round(bx)) + 3), sx_step)]
        else:
            sx_max = max(int(round(bx)), int(round(max(cand_sizes) * 0.55)))
            sx_g = [float(v) for v in range(0, max(2, sx_max), sx_step)]
        for fp in cand_fonts:
            nh = fp.suffix.lower() == ".otf"
            for sz in cand_sizes:
                cfg_specs.append((fp, sz, nh, sx_g, None))

    # Coarse sweep across candidate configs
    best_rmse = 999.0
    first_fp, first_sz, first_nh, first_sx, _ = cfg_specs[0]
    best_cfg: dict[str, Any] = {
        "font_path": str(first_fp),
        "size": int(first_sz) if first_sz.is_integer() else first_sz,
        "no_hint": first_nh,
        "sx0": float(first_sx[0]),
        "base_rel": float(round(first_sz * 0.72)),
    }
    best_pool: list[tuple[float, str, np.ndarray]] = []
    ranked_cals: list[tuple[float, dict[str, Any]]] = []

    for fp, sz, nh, sx_grid, br_grid in cfg_specs:
        sprites, advances, h_g, w_g, base_y, x_pad = _render_proportional_sprites(fp, sz, charset, no_hint=nh)
        cal_sprites = _box_mean_sprites(sprites, int(round(by)), int(round(bx))) if use_box_cal else sprites
        cur_br = br_grid if br_grid is not None else [float(v) for v in range(max(8, int(sz * 0.42)), max(18, int(sz * 0.92)), 3)]
        cfg_best_rmse = 999.0
        cfg_best_dict: dict[str, Any] | None = None
        for sx0 in sx_grid:
            for base_rel in cur_br:
                pool = _beam_point_sample_cfg(
                    cal_alpha, bx, by, cal_sprites, advances, h_g, w_g, base_y, x_pad, charset,
                    float(sx0), float(base_rel), beam_width=coarse_bw, additive=use_box_cal,
                )
                if pool and pool[0][0] < cfg_best_rmse:
                    cfg_best_rmse = pool[0][0]
                    cfg_best_dict = {
                        "font_path": str(fp),
                        "size": int(sz) if sz.is_integer() else sz,
                        "no_hint": nh,
                        "sx0": float(sx0),
                        "base_rel": float(base_rel),
                    }
                if pool and pool[0][0] < best_rmse:
                    best_rmse = pool[0][0]
                    best_cfg = dict(cfg_best_dict)  # type: ignore[arg-type]
                    best_pool = pool
        if cfg_best_dict is not None:
            ranked_cals.append((cfg_best_rmse, cfg_best_dict))

    # Build top-3 distinct (font, size, no_hint) entries for multi-line joint handoff
    ranked_cals.sort(key=lambda t: t[0])
    top_cals: list[dict[str, Any]] = []
    seen_fs: set[tuple[str, float, bool]] = set()
    for _, rc in ranked_cals:
        k = (rc["font_path"], float(rc["size"]), bool(rc["no_hint"]))
        if k not in seen_fs:
            seen_fs.add(k)
            top_cals.append(rc)
        if len(top_cals) >= 3:
            break

    # Fine refinement around winning configuration (plus fractional size ±0.5 when size is auto)
    win_fp = Path(best_cfg["font_path"])
    win_sz = float(best_cfg["size"])
    win_nh = bool(best_cfg.get("no_hint", win_fp.suffix.lower() == ".otf"))
    center_sx = float(best_cfg["sx0"])
    center_br = float(best_cfg["base_rel"])
    sx_limit = max(float(bx) + 2.0, center_sx + 4.0)

    refine_sizes = [win_sz]
    if size is None and not use_box_cal:
        refine_sizes = [win_sz - 0.5, win_sz, win_sz + 0.5]
    for r_sz in refine_sizes:
        if r_sz < 12.0:
            continue
        sprites, advances, h_g, w_g, base_y, x_pad = _render_proportional_sprites(win_fp, r_sz, charset, no_hint=win_nh)
        win_cal_sprites = _box_mean_sprites(sprites, int(round(by)), int(round(bx))) if use_box_cal else sprites
        ds_list = (-1.0, 0.0, 1.0) if r_sz == win_sz else (0.0,)
        db_list = (-1.0, -0.5, 0.0, 0.5, 1.0) if (r_sz == win_sz and not use_box_cal) else (-1.0, 0.0, 1.0)
        for ds in ds_list:
            for db in db_list:
                sx_t = center_sx + ds
                br_t = center_br + db
                if sx_t < -2.0 or sx_t >= sx_limit or br_t < 8.0:
                    continue
                pool = _beam_point_sample_cfg(
                    cal_alpha, bx, by, win_cal_sprites, advances, h_g, w_g, base_y, x_pad, charset,
                    sx_t, br_t, beam_width=beam_width, additive=use_box_cal,
                )
                if pool and pool[0][0] < best_rmse:
                    best_rmse = pool[0][0]
                    best_cfg = {
                        "font_path": str(win_fp),
                        "size": int(r_sz) if float(r_sz).is_integer() else float(r_sz),
                        "no_hint": win_nh,
                        "sx0": float(sx_t),
                        "base_rel": float(br_t),
                    }
                    best_pool = pool

    # Quick unhinted check for non-OTF winning fonts on deterministic point_sample
    if not use_box_cal and not win_nh:
        sp_nh, adv_nh, hg_nh, wg_nh, by_nh, xp_nh = _render_proportional_sprites(
            Path(best_cfg["font_path"]), float(best_cfg["size"]), charset, no_hint=True
        )
        nh_pool = _beam_point_sample_cfg(
            cal_alpha, bx, by, sp_nh, adv_nh, hg_nh, wg_nh, by_nh, xp_nh, charset,
            float(best_cfg["sx0"]), float(best_cfg["base_rel"]), beam_width=beam_width, additive=False,
        )
        if nh_pool and nh_pool[0][0] + 0.005 < best_rmse:
            best_rmse = nh_pool[0][0]
            best_cfg["no_hint"] = True
            best_pool = nh_pool

    best_cfg["top_cals"] = top_cals
    if not use_box_cal:
        # Run exact-float-pen bucketed DFA DP on the winning refined config
        dp_fp = Path(best_cfg["font_path"])
        dp_sz = float(best_cfg["size"])
        dp_nh = bool(best_cfg["no_hint"])
        dp_sx = float(best_cfg["sx0"])
        dp_br = float(best_cfg["base_rel"])
        dp_sp, dp_adv, dp_hg, dp_wg, dp_by, dp_xp = _render_proportional_sprites(dp_fp, dp_sz, charset, no_hint=dp_nh)
        dp_pool, by_ss_exact = _dp_point_sample_dfa(
            obs_alpha, bx, by, dp_sp, dp_adv, dp_hg, dp_wg, dp_by, dp_xp, charset, dp_sx, dp_br,
            subseq=subseq, not_substr=not_substr, top_k=max(32, beam_width),
            accept_any_subseq_state=accept_partial_subseq,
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
    if spec.kind == "stochastic_point" or len(norm_targets) > 1:
        ranked, best_ll, positions, best_text, phys_only, honest_text = _solve_proportional_stochastic(
            norm_targets,
            obs_alphas,
            spec,
            bx,
            by,
            Path(best_cfg["font_path"]),
            float(best_cfg["size"]),
            charset,
            float(best_cfg["sx0"]),
            float(best_cfg["base_rel"]),
            lang=lang,
            lm_weight=lm_weight,
            beam_width=min(beam_width, 24),
            margin=margin,
            no_hint=bool(best_cfg.get("no_hint", False)),
            subseq=subseq,
            not_substr=not_substr,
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
