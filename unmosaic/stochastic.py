"""Compatibility facade + monospace box_hist solver for randomized-perturbation mosaics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from unmosaic.grid import extract_active_alpha_grids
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
from unmosaic.lattice import (
    _empirical_bit_budget,
    _is_subseq,
    _kmp_table_np,
    solve_cjk_or_mixed_lattice,
    solve_proportional_lattice,
)
from unmosaic.lm import LanguageModel
from unmosaic.paths import list_proportional_fonts
from unmosaic.raster import (
    _box_mean_2d,
    build_glyph_bank,
    get_alphabet,
    get_variants,
    render_line,
    render_sprite_bank,
)
from unmosaic.schema import (
    CandidateResult,
    DegradationSpec,
    PositionInfo,
    RegionBox,
    RegionResult,
    ResidualMetrics,
)

__all__ = [
    "estimate_stochastic_spec",
    "solve_stochastic_line",
    "solve_proportional_line",
    "solve_proportional_box_hist",
    "solve_cjk_point_line",
    "_extract_active_alpha_grids_with_coords",
    "_is_subseq",
]


def _extract_active_alpha_grids_with_coords(
    arrs: list[np.ndarray],
    spec: DegradationSpec,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    alphas, xs_rel, ys_rel, _, _ = extract_active_alpha_grids(arrs, spec)
    return alphas, xs_rel, ys_rel


def estimate_stochastic_spec(target: np.ndarray, base_spec: DegradationSpec) -> DegradationSpec:
    """Estimate background noise floor and fill reasonable stochastic defaults when unset."""
    arr = to_luma(target)
    boxes = block_boxes(arr.shape[0], arr.shape[1], base_spec)
    stds, means = [], []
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


def _resolve_chars(alphabet_name: str, extra_chars: str) -> str:
    if alphabet_name == "custom":
        return "".join(dict.fromkeys(extra_chars))
    return get_alphabet(alphabet_name, extra=extra_chars)


def _local_slot_spec(spec: DegradationSpec, slot_x0_int: int) -> DegradationSpec:
    bx = float(spec.block_x)
    return DegradationSpec(
        kind=spec.kind,
        block_x=spec.block_x,
        block_y=spec.block_y,
        offset_x=(float(spec.offset_x) - float(slot_x0_int)) % bx,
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
                prefix + s + suffix, font_path, size=size, width=width, height=height,
                x=px, baseline=baseline, advance=advance, fg=spec.fg, bg=spec.bg, backend=backend,
            )
            for s in lines
        ],
        axis=0,
    )
    hists, mins, maxs = build_block_distributions(imgs, spec, n_bins=n_bins)
    total = np.zeros(len(lines), dtype=np.float32)
    for ov in obs_vecs:
        total += score_marginal_log_likelihood(ov, hists, mins, maxs, obs_sigma=obs_sigma, dither_bound=spec.dither_bound)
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
    """Two-pass marginalized likelihood decoder + fixed-context full-alphabet tie audit (monospace)."""
    if not targets:
        raise ValueError("targets must contain at least one image frame")
    norm_targets = [to_luma(t) for t in targets]
    h, w = norm_targets[0].shape
    eval_spec = DegradationSpec(
        kind=spec.kind if spec.is_stochastic else "stochastic_point",
        block_x=spec.block_x, block_y=spec.block_y, offset_x=spec.offset_x, offset_y=spec.offset_y,
        sample_dx=spec.sample_dx, sample_dy=spec.sample_dy, sigma_x=spec.sigma_x, sigma_y=spec.sigma_y,
        jitter_radius=spec.jitter_radius, scatter_radius=spec.scatter_radius,
        noise_std=spec.noise_std, dither_bound=spec.dither_bound,
        scale_x=1.0, scale_y=1.0, colorspace=spec.colorspace, fg=spec.fg, bg=spec.bg,
    )
    obs_sigma = max(10.0, float(eval_spec.noise_std) * 1.5 + 4.0)
    obs_vecs = [extract_block_values(t, eval_spec) for t in norm_targets]
    chars = _resolve_chars(alphabet_name, extra_chars)
    lm = LanguageModel(lang=lang)
    cell_w = max(8, int(math.ceil(advance + 6)))
    pad = max(float(eval_spec.block_x), float(eval_spec.jitter_radius), float(eval_spec.scatter_radius))
    kept, bank = build_glyph_bank(
        chars, font_path, size=size, cell_w=cell_w, cell_h=h, x_off=0.0, baseline=baseline,
        fg=eval_spec.fg, bg=eval_spec.bg, backend=backend, use_cache=(alphabet_name != "custom"),
    )
    n_chars = len(kept)
    if n_chars == 0:
        raise ValueError("No renderable characters in alphabet")

    base_line = render_line(
        prefix + (" " * count) + suffix, font_path, size=size, width=w, height=h,
        x=x - len(prefix) * advance, baseline=baseline, advance=advance, fg=eval_spec.fg, bg=eval_spec.bg, backend=backend,
    )

    phys_chars: list[str] = []
    slot_topk: list[list[tuple[str, float]]] = []
    chunk_size = 2048
    bx, ox = float(eval_spec.block_x), float(eval_spec.offset_x) % float(eval_spec.block_x)

    for i in range(count):
        sx_f = x + i * advance
        in0 = int(math.ceil((sx_f - ox) / bx) * bx + ox)
        in1 = int(math.floor((sx_f + advance - ox) / bx) * bx + ox)
        if in1 - in0 < bx:
            in0 = int(math.floor((sx_f - ox) / bx) * bx + ox)
            in1 = int(math.ceil((sx_f + advance - ox) / bx) * bx + ox)
        snap0, snap1 = max(0, in0), min(w, max(max(0, in0) + 1, in1))
        cw = snap1 - snap0
        local_spec = _local_slot_spec(eval_spec, snap0)
        local_obs = [extract_block_values(t[:, snap0:snap1], local_spec) for t in norm_targets]
        scores = np.empty(n_chars, dtype=np.float32)
        bg_crop = base_line[:, snap0:snap1]
        insert_x = int(round(sx_f - snap0))
        src_x0, dst_x0 = max(0, -insert_x), max(0, insert_x)
        copy_w = min(cell_w - src_x0, cw - dst_x0)
        for start in range(0, n_chars, chunk_size):
            end = min(n_chars, start + chunk_size)
            canvas = np.broadcast_to(bg_crop[None, :, :], (end - start, h, cw)).copy()
            if copy_w > 0:
                gs = bank[start:end, :, src_x0 : src_x0 + copy_w]
                if eval_spec.fg < eval_spec.bg:
                    canvas[:, :, dst_x0 : dst_x0 + copy_w] = np.minimum(canvas[:, :, dst_x0 : dst_x0 + copy_w], gs)
                else:
                    canvas[:, :, dst_x0 : dst_x0 + copy_w] = np.maximum(canvas[:, :, dst_x0 : dst_x0 + copy_w], gs)
            hists, mins, maxs = build_block_distributions(canvas, local_spec, n_bins=n_bins)
            ll = np.zeros(end - start, dtype=np.float32)
            for ov in local_obs:
                ll += score_marginal_log_likelihood(ov, hists, mins, maxs, obs_sigma=obs_sigma, dither_bound=eval_spec.dither_bound)
            scores[start:end] = ll
        order = np.argsort(-scores)
        phys_chars.append(kept[int(order[0])])
        slot_topk.append([(kept[int(idx)], float(scores[idx])) for idx in order[: min(top_k, n_chars)]])

    phys_only_text = "".join(phys_chars)
    beams: list[tuple[float, str]] = [(0.0, "")]
    for i in range(count):
        expanded: list[tuple[float, str]] = []
        cands_i = slot_topk[i][: min(top_k, max(8, beam_width))]
        for _sc, pref in beams:
            for ch, _ch_ll in cands_i:
                seq = pref + ch
                lm_s = lm_weight * lm.score_sequence(seq) if lm_weight > 0.0 else 0.0
                base_phys = sum(dict(slot_topk[j]).get(seq[j], -50.0) for j in range(len(seq)))
                expanded.append((base_phys + lm_s, seq))
        expanded.sort(key=lambda item: item[0], reverse=True)
        beams = expanded[:beam_width]

    beam_texts = [seq for _, seq in beams]
    if phys_only_text not in beam_texts:
        beam_texts.append(phys_only_text)
    full_lls = _score_full_lines_batch(
        beam_texts, obs_vecs, eval_spec, font_path, size, x, baseline, advance, w, h, backend, prefix, suffix, obs_sigma, n_bins=n_bins
    )
    joint_scores = [float(full_lls[k]) + (lm_weight * lm.score_sequence(beam_texts[k]) if lm_weight > 0.0 else 0.0) for k in range(len(beam_texts))]
    best_idx = int(np.argmax(joint_scores))
    best_text = beam_texts[best_idx]
    best_ll = float(full_lls[best_idx])

    positions: list[PositionInfo] = []
    honest_chars: list[str] = []
    best_chars = list(best_text)
    for _round in range(2):
        improved = False
        round_pos: list[PositionInfo] = []
        round_honest: list[str] = []
        for i in range(count):
            ctx_str = list(prefix + "".join(best_chars) + suffix)
            ctx_str[len(prefix) + i] = " "
            ctx_img = render_line(
                "".join(ctx_str), font_path, size=size, width=w, height=h,
                x=x - len(prefix) * advance, baseline=baseline, advance=advance, fg=eval_spec.fg, bg=eval_spec.bg, backend=backend,
            )
            sx_f = x + i * advance
            snap0 = max(0, int(math.floor((max(0, int(math.floor(sx_f - pad))) - ox) / bx) * bx + ox))
            snap1 = min(w, int(math.ceil((min(w, int(math.ceil(sx_f + advance + pad))) - ox) / bx) * bx + ox))
            cw = max(1, snap1 - snap0)
            local_spec = _local_slot_spec(eval_spec, snap0)
            local_obs = [extract_block_values(t[:, snap0:snap1], local_spec) for t in norm_targets]
            bg_crop = ctx_img[:, snap0:snap1]
            insert_x = int(round(sx_f - snap0))
            src_x0, dst_x0 = max(0, -insert_x), max(0, insert_x)
            copy_w = min(cell_w - src_x0, cw - dst_x0)
            scores = np.empty(n_chars, dtype=np.float32)
            for start in range(0, n_chars, chunk_size):
                end = min(n_chars, start + chunk_size)
                canvas = np.broadcast_to(bg_crop[None, :, :], (end - start, h, cw)).copy()
                if copy_w > 0:
                    gs = bank[start:end, :, src_x0 : src_x0 + copy_w]
                    if eval_spec.fg < eval_spec.bg:
                        canvas[:, :, dst_x0 : dst_x0 + copy_w] = np.minimum(canvas[:, :, dst_x0 : dst_x0 + copy_w], gs)
                    else:
                        canvas[:, :, dst_x0 : dst_x0 + copy_w] = np.maximum(canvas[:, :, dst_x0 : dst_x0 + copy_w], gs)
                hists, mins, maxs = build_block_distributions(canvas, local_spec, n_bins=n_bins)
                ll = np.zeros(end - start, dtype=np.float32)
                for ov in local_obs:
                    ll += score_marginal_log_likelihood(ov, hists, mins, maxs, obs_sigma=obs_sigma, dither_bound=eval_spec.dither_bound)
                scores[start:end] = ll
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
            top_ch, tied_best, local_gap, is_unc, cred95, top_list = calibrate_ties(scores, kept, margin=margin, min_gap=min_gap, is_log_lik=True)
            disp = "□" if is_unc else best_chars[i]
            round_honest.append(disp)
            round_pos.append(PositionInfo(
                index=i, best_char=best_chars[i], phys_char=top_ch, display_char=disp,
                tied_best=tied_best, local_gap=round(local_gap, 4), is_uncertain=is_unc, credible_set_95=cred95, top=top_list,
            ))
        positions, honest_chars = round_pos, round_honest
        if not improved:
            break

    best_text = "".join(best_chars)
    if best_text not in beam_texts:
        beam_texts.append(best_text)
        extra_ll = _score_full_lines_batch(
            [best_text], obs_vecs, eval_spec, font_path, size, x, baseline, advance, w, h, backend, prefix, suffix, obs_sigma, n_bins=n_bins
        )
        full_lls = np.concatenate([full_lls, extra_ll])
        joint_scores.append(float(extra_ll[0]) + (lm_weight * lm.score_sequence(best_text) if lm_weight > 0.0 else 0.0))
        best_ll = float(extra_ll[0])

    best_clean = render_line(
        prefix + best_text + suffix, font_path, size=size, width=w, height=h,
        x=x - len(prefix) * advance, baseline=baseline, advance=advance, fg=eval_spec.fg, bg=eval_spec.bg, backend=backend,
    )
    det_ref = apply_forward(
        best_clean,
        DegradationSpec(kind="mean_srgb", block_x=eval_spec.block_x, block_y=eval_spec.block_y, offset_x=eval_spec.offset_x, offset_y=eval_spec.offset_y, fg=eval_spec.fg, bg=eval_spec.bg),
    )
    metrics = score_residual(det_ref, norm_targets[0], spec=eval_spec)
    metrics.log_likelihood = round(best_ll, 4)
    ranked = sorted(
        [
            CandidateResult(text=beam_texts[k], score=round(joint_scores[k], 4), engine="unmosaic.stochastic", is_log_lik=True, note=f"ll={float(full_lls[k]):.2f}")
            for k in range(len(beam_texts))
        ],
        key=lambda c: c.score,
        reverse=True,
    )
    return RegionResult(
        region_id=1, box=RegionBox(x=0, y=0, w=w, h=h), spec=eval_spec, engine="unmosaic.stochastic",
        best_text=best_text, phys_only_text=phys_only_text, honest_text="".join(honest_chars),
        metrics=metrics, positions=positions, candidates=ranked[:8],
        variants=get_variants(best_text) if lang != "en" else [],
        notes=[f"frames={len(norm_targets)}", f"obs_sigma={obs_sigma:.1f}", f"alphabet={len(kept)}"],
    )


def solve_proportional_box_hist(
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
    n_bins: int = 16,
) -> tuple[RegionResult, dict[str, Any]]:
    """Compact pure-NumPy 16-bin box_hist solver for full-block uniform random stochastic_point."""
    norm_targets = [to_luma(t) for t in targets]
    h, w = norm_targets[0].shape[:2]
    obs_alphas, xs_rel, ys_rel = _extract_active_alpha_grids_with_coords(targets, spec)
    obs_alpha = obs_alphas[0]
    cal_alpha = np.mean(obs_alphas, axis=0)
    bx, by = float(spec.block_x), float(spec.block_y)
    h_blk, obs_bits, n_active = _empirical_bit_budget(obs_alpha)
    cand_fonts = list(font_paths) if font_paths else list_proportional_fonts(charset=charset)
    if calibration is not None:
        fp_win = Path(calibration["font_path"])
        sz_win = float(calibration["size"])
        nh_win = bool(calibration.get("no_hint", False))
        sx_win = float(calibration["sx0"])
        br_win = float(calibration.get("base_rel", round(sz_win * 0.72)))
    else:
        from unmosaic.native import MODEL_EXACT, dp_batch_score

        fp_win = cand_fonts[0]
        sz_win = float(size) if size is not None else float(sizes[0] if sizes else 42.0)
        nh_win = fp_win.suffix.lower() == ".otf"
        sx_win = 0.0
        br_win = float(round(sz_win * 0.72))
        cal_bh, cal_bw = max(1, int(round(by))), max(1, int(round(bx)))
        best_err = 1e12
        for fp in cand_fonts[:6]:
            nh = fp.suffix.lower() == ".otf"
            c_sizes = [float(size)] if size is not None else ([float(s) for s in sizes] if sizes else [max(16.0, float(int(round(bx * 3.5))))])
            for sz in c_sizes:
                sp, adv, _g2, _hg, _wg, by_g, xp_g = render_sprite_bank(fp, sz, charset, no_hint=nh)
                csp = _box_mean_2d(sp, cal_bh, cal_bw)
                sx_vals = list(range(0, max(2, int(round(bx)) + 3), 2))
                br_vals = list(range(max(8, int(sz * 0.42)), max(18, int(sz * 0.90)), 2))
                sx_a = np.repeat(np.array(sx_vals, dtype=np.int32), len(br_vals))
                br_a = np.tile(np.array(br_vals, dtype=np.int32), len(sx_vals))
                scores = dp_batch_score(
                    cal_alpha[None].astype(np.float32), xs_rel, ys_rel, csp, adv, by_g, xp_g,
                    sx_a, br_a, model=MODEL_EXACT, q=2,
                )
                bi = int(np.argmin(scores))
                if float(scores[bi]) < best_err:
                    best_err = float(scores[bi])
                    fp_win, sz_win, nh_win = fp, sz, nh
                    sx_win, br_win = float(sx_a[bi]), float(br_a[bi])

    # Full 16-bin marginalized DP around winning alignment
    sprites, advances, _, h_g, w_g, base_y, x_pad = render_sprite_bank(fp_win, sz_win, charset, no_hint=nh_win)
    n_rows, n_cols = obs_alpha.shape
    n_c = len(charset)
    mean_adv = float(np.mean(advances))
    obs_sigma = max(12.0, float(spec.noise_std) * 1.5 + 8.0)
    eff_sigma = max(obs_sigma, 255.0 / max(1, n_bins) * 0.65)
    tol = 3.0 * eff_sigma + float(spec.dither_bound)
    centers = np.linspace(0.0, 255.0, n_bins, dtype=np.float32)
    step = 255.0 / float(n_bins - 1)
    obs_stack = np.stack([(1.0 - oa) * 255.0 for oa in obs_alphas], axis=0).astype(np.float32)
    m_frames = obs_stack.shape[0]
    obs_weights = np.exp(-0.5 * ((obs_stack[..., None] - centers[None, None, None, :]) / eff_sigma) ** 2).astype(np.float32)

    def _run_box_dp(sx_v: float, br_v: float) -> tuple[list[tuple[float, str]], float, str]:
        xs_int = np.round(sx_v + (np.arange(n_cols, dtype=np.float32) - 1.0) * bx).astype(np.int32)
        ys_int = np.round(base_y - br_v + (np.arange(n_rows, dtype=np.float32) - 1.0) * by).astype(np.int32)
        win_hy, win_hx = max(1, int(round(by * 0.5))), max(1, int(round(bx * 0.5)))
        sp_ink = (1.0 - sprites) * 255.0
        pad_ink = np.pad(sp_ink, ((0, 0), (win_hy, win_hy), (win_hx, win_hx)), mode="constant", constant_values=255.0)
        g_hists = np.zeros((n_c, n_rows, w_g, n_bins), dtype=np.float32)
        g_mins = np.empty((n_c, n_rows, w_g), dtype=np.float32)
        g_maxs = np.empty((n_c, n_rows, w_g), dtype=np.float32)
        ci_idx = np.arange(n_c)[:, None]
        for ri in range(n_rows):
            yc = int(ys_int[ri])
            if yc + 2 * win_hy + 1 <= 0 or yc >= h_g + 2 * win_hy:
                g_hists[:, ri, :, -1] = 1.0
                g_mins[:, ri, :] = g_maxs[:, ri, :] = 255.0
                continue
            strip = pad_ink[:, max(0, yc) : min(h_g + 2 * win_hy, yc + 2 * win_hy + 1), :]
            for dx in range(w_g):
                patch = strip[:, :, dx : dx + 2 * win_hx + 1].reshape(n_c, -1)
                g_mins[:, ri, dx] = patch.min(axis=1)
                g_maxs[:, ri, dx] = patch.max(axis=1)
                pos = np.clip(patch / step, 0.0, float(n_bins - 1) - 1e-6)
                lo = pos.astype(np.int32)
                fr = (pos - lo).astype(np.float32)
                h_dx = np.zeros((n_c, n_bins), dtype=np.float32)
                np.add.at(h_dx, (ci_idx, lo), 1.0 - fr)
                np.add.at(h_dx, (ci_idx, np.minimum(lo + 1, n_bins - 1)), fr)
                g_hists[:, ri, dx, :] = h_dx / max(1, patch.shape[1])

        bg_ll_col = np.zeros(n_cols, dtype=np.float32)
        for m in range(m_frames):
            viol = np.maximum(0.0, 255.0 - tol - obs_stack[m])
            bg_ll_col += (np.log(np.maximum(obs_weights[m, :, :, -1], 1e-9)) - 0.5 * (viol / eff_sigma) ** 2).sum(axis=0)
        cum_bg = np.concatenate([[0.0], np.cumsum(bg_ll_col)])
        dx_ll_int = np.zeros((n_c, n_cols, w_g), dtype=np.float32)
        dx_ll_bnd = np.zeros((n_c, n_cols, w_g), dtype=np.float32)
        for m in range(m_frames):
            for k in range(n_cols):
                probs = np.einsum("crdn,rn->crd", g_hists, obs_weights[m, :, k, :])
                lp = np.log(np.maximum(probs, 1e-9))
                o_m = obs_stack[m, :, k][None, :, None]
                viol = np.maximum(0.0, g_mins - tol - o_m) + np.maximum(0.0, o_m - (g_maxs + tol))
                dx_ll_bnd[:, k, :] += lp.sum(axis=1)
                dx_ll_int[:, k, :] += (lp - 0.5 * (viol / eff_sigma) ** 2).sum(axis=1)

        max_x = max(1, int(xs_int[-1]))
        min_end = max(0.5 * mean_adv, float(xs_int[-2]) - max(2.0, bx)) if n_cols >= 2 else 1.0
        k_start = int(np.searchsorted(xs_int, 0))
        q = 2
        max_b = int(math.ceil(max_x * q)) + max(20, int(math.ceil(float(np.max(advances)))) * q)
        kmp = _kmp_table_np(not_substr, charset) if not_substr else None
        n_sub, n_forb = len(subseq), len(not_substr)
        nf = max(1, n_forb)
        bnd_margin = max(2.0, 0.45 * bx)
        buckets: list[dict[int, list[tuple[float, float, str, int, int]]]] = [{} for _ in range(max_b + 1)]
        buckets[0][0] = [(float(cum_bg[k_start]), 0.0, "", -1, 0)]
        term: list[tuple[float, int, str]] = []
        for b in range(max_b):
            sm = buckets[b]
            if not sm:
                continue
            max_ll = max(v[0][0] for v in sm.values())
            for st, ents in sm.items():
                ss, ks = st // nf, st % nf
                for ll, pen, txt, last_ci, prev_p in ents:
                    if len(sm) > 1 and ll < max_ll - 18.0:
                        continue
                    p_int = int(round(pen))
                    if pen >= min_end:
                        ke = int(np.searchsorted(xs_int, p_int))
                        ke_bg = min(n_cols, int(np.searchsorted(xs_int, p_int + win_hx, side="right")))
                        tail = sum(float(dx_ll_bnd[last_ci, kk, int(xs_int[kk]) - prev_p + x_pad]) if (last_ci >= 0 and 0 <= int(xs_int[kk]) - prev_p + x_pad < w_g) else float(bg_ll_col[kk]) for kk in range(ke, ke_bg))
                        term.append((ll + tail + float(cum_bg[n_cols] - cum_bg[ke_bg]), ss, txt))
                    if p_int >= max_x:
                        continue
                    k0 = int(np.searchsorted(xs_int, p_int))
                    for ci, ch in enumerate(charset):
                        nks = int(kmp[ks, ci]) if (kmp is not None) else 0
                        if kmp is not None and nks == n_forb:
                            continue
                        np_x = pen + float(advances[ci])
                        nb = int(round(np_x * q))
                        if nb > max_b:
                            continue
                        k1 = int(np.searchsorted(xs_int, int(round(np_x))))
                        if pen >= min_end and k1 <= k0:
                            continue
                        step_ll = 0.0
                        for kk in range(k0, k1):
                            dx = int(xs_int[kk]) - p_int + x_pad
                            if 0 <= dx < w_g:
                                near = (xs_int[kk] - pen < bnd_margin) or (np_x - xs_int[kk] < bnd_margin)
                                step_ll += float(dx_ll_bnd[ci, kk, dx] if near else dx_ll_int[ci, kk, dx])
                            else:
                                step_ll += float(bg_ll_col[kk])
                        nss = ss + 1 if (n_sub > 0 and ss < n_sub and ch == subseq[ss]) else ss
                        nst = nss * nf + nks
                        nll = ll + step_ll
                        dst = buckets[nb].setdefault(nst, [])
                        dst.append((nll, np_x, txt + ch, ci, p_int))
                        dst.sort(key=lambda e: e[0], reverse=True)
                        if len(dst) > 4:
                            del dst[4:]
        matched = [(ll, t) for ll, ss, t in term if ss == n_sub] if subseq else []
        pool = matched if matched else [(ll, t) for ll, _, t in term]
        pool.sort(key=lambda t: t[0], reverse=True)
        uniq: list[tuple[float, str]] = []
        seen: set[str] = set()
        for ll, t in pool:
            if t and t not in seen:
                seen.add(t)
                uniq.append((float(ll), t))
                if len(uniq) >= max(32, beam_width):
                    break
        if not uniq:
            return [(0.0, charset[0])], 0.0, charset[0]
        return uniq, uniq[0][0], uniq[0][1]

    def _rescore_canvas_exact(texts: list[str], sx_v: float, br_v: float) -> tuple[list[tuple[float, str]], float, str]:
        pad_l = max(4, int(math.ceil(max(bx * 1.5, sx_v + bx))))
        max_pen = max(mean_adv, float(max(1, n_cols - 2)) * bx) + 1.5 * mean_adv
        can_w = max(int(math.ceil(max_pen + bx * 2)), int(math.ceil(n_cols * bx))) + pad_l
        can_h = int(math.ceil((n_rows + 1) * by)) + 8
        y_top = int(round(base_y - br_v - 1.5 * by))
        x_org = float(pad_l) - sx_v
        sy0, sy1 = max(0, y_top), min(h_g, y_top + can_h)
        dy0, sh = max(0, -y_top), max(0, min(h_g, y_top + can_h) - max(0, y_top))
        sp_ink = (1.0 - sprites[:, sy0:sy1, :]) * 255.0
        cmap = {ch: ci for ci, ch in enumerate(charset)}
        fin = np.full((len(texts), can_h, can_w), 255.0, dtype=np.float32)
        for ti, txt in enumerate(texts):
            pen_x = 0.0
            for ch in txt:
                ci = cmap[ch]
                gx = int(round(x_org + pen_x - x_pad))
                s0, d0 = max(0, -gx), max(0, gx)
                cw = min(w_g - s0, can_w - d0)
                if sh > 0 and cw > 0:
                    fin[ti, dy0 : dy0 + sh, d0 : d0 + cw] = np.minimum(fin[ti, dy0 : dy0 + sh, d0 : d0 + cw], sp_ink[ci, :, s0 : s0 + cw])
                pen_x += float(advances[ci])
        b_n = len(texts)
        ll_tot = np.zeros(b_n, dtype=np.float32)
        r_idx = np.arange(b_n)[:, None]
        for r in range(n_rows):
            y0 = max(0, int(round(r * by)))
            y1 = min(can_h, max(y0 + 1, int(round((r + 1) * by))))
            for c in range(n_cols):
                xc = float(pad_l) + (c - 1) * bx
                x0 = max(0, int(round(xc - 0.5 * bx)))
                x1 = min(can_w, max(x0 + 1, int(round(xc + 0.5 * bx))))
                patch = fin[:, y0:y1, x0:x1].reshape(b_n, -1)
                mins, maxs = patch.min(axis=1), patch.max(axis=1)
                pos = np.clip(patch / step, 0.0, float(n_bins - 1) - 1e-6)
                lo = pos.astype(np.int32)
                fr = (pos - lo).astype(np.float32)
                hist = np.zeros((b_n, n_bins), dtype=np.float32)
                np.add.at(hist, (r_idx, lo), 1.0 - fr)
                np.add.at(hist, (r_idx, np.minimum(lo + 1, n_bins - 1)), fr)
                hist /= max(1, patch.shape[1])
                for m in range(m_frames):
                    probs = hist @ obs_weights[m, r, c]
                    o_m = obs_stack[m, r, c]
                    viol = np.maximum(0.0, mins - tol - o_m) + np.maximum(0.0, o_m - (maxs + tol))
                    ll_tot += np.log(np.maximum(probs, 1e-9)) - 0.5 * (viol / eff_sigma) ** 2
        order = np.argsort(-ll_tot)
        out_r = [(float(ll_tot[int(i)]), texts[int(i)]) for i in order]
        return out_r, out_r[0][0], out_r[0][1]

    def _eval_box_aligned(sx_v: float, br_v: float) -> tuple[list[tuple[float, str]], float, str]:
        dp_r, _, _ = _run_box_dp(sx_v, br_v)
        return _rescore_canvas_exact([t for _, t in dp_r], sx_v, br_v)

    best_st = None
    best_sx, best_br = sx_win, br_win
    if obs_alpha.shape[1] <= 20:
        for ds in (-1.0, 0.0, 1.0):
            for db in (-2.0, 0.0, 2.0):
                sx_t, br_t = sx_win + ds, br_win + db
                if sx_t < -2.0 or br_t < 8.0:
                    continue
                cand = _eval_box_aligned(sx_t, br_t)
                if best_st is None or cand[1] > best_st[1]:
                    best_st, best_sx, best_br = cand, sx_t, br_t
        for db_f in (-1.0, 1.0):
            br_t = best_br + db_f
            if br_t < 8.0:
                continue
            cand = _eval_box_aligned(best_sx, br_t)
            if cand[1] > best_st[1]:
                best_st, best_br = cand, br_t
    ranked, best_ll, phys_best = best_st if best_st is not None else _eval_box_aligned(sx_win, br_win)
    sx_win, br_win = best_sx, best_br
    lm = LanguageModel(lang=lang) if lm_weight > 0.0 else None
    if lm is not None:
        ranked = sorted([(ll + lm_weight * lm.score_sequence(t), t) for ll, t in ranked], key=lambda item: item[0], reverse=True)
    best_text = ranked[0][1]
    scores_arr = np.array([s for s, _ in ranked], dtype=np.float64)
    probs = np.exp(np.clip(scores_arr - scores_arr[0], -80.0, 0.0))
    probs /= max(1e-12, float(np.sum(probs)))
    cum = np.cumsum(probs)
    k_cred = max(1, int(np.searchsorted(cum, 0.95) + 1))
    cred_texts = [ranked[i][1] for i in range(min(k_cred, len(ranked)))]
    positions: list[PositionInfo] = []
    honest_chars: list[str] = []
    for i, ch in enumerate(best_text):
        alts = list(dict.fromkeys(t[i] for t in cred_texts if i < len(t)))
        p_pos = float(sum(probs[k] for k, (_, t) in enumerate(ranked[: len(probs)]) if i < len(t) and t[i] == ch))
        is_u = len(alts) > 1 or p_pos < 0.80
        disp = "□" if is_u else ch
        honest_chars.append(disp)
        positions.append(PositionInfo(
            index=i, best_char=ch, phys_char=phys_best[i] if i < len(phys_best) else ch,
            display_char=disp, tied_best=max(1, len(alts)),
            local_gap=round(float(scores_arr[0] - scores_arr[1]) if len(scores_arr) > 1 else 10.0, 4),
            is_uncertain=is_u, credible_set_95=alts[:16],
        ))
    cands = [CandidateResult(text=t, score=round(s, 4), engine="unmosaic.proportional_stochastic", is_log_lik=True) for s, t in ranked[:8]]
    cfg = {"font_path": str(fp_win), "size": sz_win, "no_hint": nh_win, "b_orig": bx, "sx0": sx_win, "base_rel": br_win, "n_cols": n_cols}
    return (
        RegionResult(
            region_id=1, box=RegionBox(x=0, y=0, w=w, h=h), spec=spec, engine="unmosaic.proportional_stochastic",
            best_text=best_text, phys_only_text=phys_best, honest_text="".join(honest_chars),
            metrics=ResidualMetrics(rmse=0.0, mae=0.0, max_err=0.0, log_likelihood=round(best_ll, 4)),
            positions=positions, candidates=cands,
            notes=[f"font={fp_win.name}", f"size={sz_win}", f"sx0={sx_win:.1f}", f"base_rel={br_win:.1f}", f"grid={n_rows}x{n_cols}", "likelihood_model=box_hist", f"H_block={h_blk:.2f}b", f"obs_bits={obs_bits:.1f}b/{n_active}blk", f"frames={m_frames}", f"charset={len(charset)}"],
        ),
        cfg,
    )


def _beam_box_score(
    obs_alpha: np.ndarray,
    bx: float,
    by: float,
    cal_sprites: np.ndarray,
    advances: np.ndarray,
    h_g: int,
    w_g: int,
    base_y: int,
    x_pad: int,
    sx0: float,
    base_rel: float,
) -> float:
    n_rows, n_cols = obs_alpha.shape
    xs_int = np.round(sx0 + (np.arange(n_cols, dtype=np.float32) - 1.0) * bx).astype(np.int32)
    ys_int = np.round(base_y - base_rel + (np.arange(n_rows, dtype=np.float32) - 1.0) * by).astype(np.int32)
    valid_y = (ys_int >= 0) & (ys_int < h_g)
    sp_y = cal_sprites[:, np.clip(ys_int, 0, h_g - 1), :] * valid_y[None, :, None]
    err = 0.0
    for k in range(n_cols):
        err += float(np.min(np.sum((sp_y - obs_alpha[None, :, k : k + 1]) ** 2, axis=1)))
    return err


def solve_proportional_line(*args: Any, **kwargs: Any) -> tuple[RegionResult, dict[str, Any]]:
    """Backward-compatible entry point delegating to unmosaic.lattice.solve_proportional_lattice."""
    return solve_proportional_lattice(*args, **kwargs)


def solve_cjk_point_line(*args: Any, **kwargs: Any) -> tuple[RegionResult, dict[str, Any]]:
    """Backward-compatible entry point delegating to unmosaic.lattice.solve_cjk_or_mixed_lattice."""
    return solve_cjk_or_mixed_lattice(*args, **kwargs)
