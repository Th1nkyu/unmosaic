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
