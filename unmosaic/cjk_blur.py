"""Nyquist-subsampled pairwise-Markov CJK Gaussian blur decoder via Rust core."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from unmosaic.kernel import (
    calibrate_ties,
    score_residual,
    separable_gaussian_blur,
    to_luma,
)
from unmosaic.lattice import _decode_cjk_box_mean_final
from unmosaic.lm import LanguageModel
from unmosaic.native import MODEL_EXACT, cjk_slot_batch
from unmosaic.raster import get_alphabet, get_variants, render_line, render_sprite_bank
from unmosaic.schema import (
    CandidateResult,
    DegradationSpec,
    PositionInfo,
    RegionBox,
    RegionResult,
)


def estimate_blur_params(
    target: np.ndarray,
    *,
    font_path: Path,
    size: int | None = None,
    sigma: float | None = None,
    count: int | None = None,
) -> tuple[int, float, int, float, float, float, int, int]:
    """Estimate (size, sigma, count, x, baseline, advance, fg, bg) from a blurred single line."""
    arr = to_luma(target)
    h, w = arr.shape
    median = float(np.median(arr))
    if median >= 127.0:
        bg = int(round(float(np.clip(np.percentile(arr, 98), 128.0, 255.0))))
        fg = 0
    else:
        bg = int(round(float(np.clip(np.percentile(arr, 2), 0.0, 40.0))))
        fg = 255

    ink_mask = np.abs(arr - float(bg)) > max(10.0, abs(float(bg - fg)) * 0.12)
    rows = np.where(ink_mask.any(axis=1))[0]
    cols = np.where(ink_mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        est_size = int(size) if size is not None else max(16, int(round(h * 0.65)))
        est_sigma = float(sigma) if sigma is not None else 2.5
        est_count = int(count) if count is not None else max(1, int(round(w / max(1, est_size))))
        return est_size, est_sigma, est_count, 4.0, h * 0.75, float(est_size), fg, bg

    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    est_sigma = float(sigma) if sigma is not None else 2.5
    if sigma is None:
        gx = np.abs(np.diff(arr[y0:y1, :], axis=1))
        max_g = float(gx.max()) if gx.size else 1.0
        contrast = max(1.0, abs(float(bg - fg)))
        est_sigma = float(np.clip(contrast / (math.sqrt(2.0 * math.pi) * max(1.0, max_g)), 0.8, 6.0))
        est_sigma = round(est_sigma * 2.0) / 2.0

    est_size = int(size) if size is not None else max(12, min(96, int(round((y1 - y0) - 1.5 * est_sigma))))
    est_adv = float(est_size)
    ink_w = max(1.0, float(x1 - x0) - 2.0 * est_sigma)
    est_count = int(count) if count is not None else max(1, int(round(ink_w / est_adv)))
    est_x = max(0.0, float(x0) + est_sigma)
    est_base = float(y0 + (y1 - y0) * 0.78)
    return est_size, est_sigma, est_count, est_x, est_base, est_adv, fg, bg


def solve_cjk_blur_line(
    target: np.ndarray,
    *,
    font_path: Path,
    size: int | None = None,
    sigma: float | None = None,
    count: int | None = None,
    x: float | None = None,
    baseline: float | None = None,
    advance: float | None = None,
    fg: int | None = None,
    bg: int | None = None,
    alphabet_name: str = "common",
    extra_chars: str = "",
    lm_weight: float = 0.15,
    prefix: str = "",
    suffix: str = "",
    beam_width: int = 16,
    top_k: int = 32,
    margin: float = 0.0,
    min_gap: float = 0.5,
    backend: str = "freetype",
) -> RegionResult:
    """Decode a single-line CJK Gaussian-blurred image with Nyquist-subsampled pairwise-Markov DP."""
    arr = to_luma(target)
    h, w = arr.shape
    p_size, p_sigma, p_count, p_x, p_base, p_adv, p_fg, p_bg = estimate_blur_params(
        arr, font_path=font_path, size=size, sigma=sigma, count=count
    )
    use_size = int(size) if size is not None else p_size
    use_sigma = float(sigma) if sigma is not None else p_sigma
    use_count = int(count) if count is not None else p_count
    use_x = float(x) if x is not None else p_x
    use_base = float(baseline) if baseline is not None else p_base
    use_adv = float(advance) if advance is not None else p_adv
    use_fg = int(fg) if fg is not None else p_fg
    use_bg = int(bg) if bg is not None else p_bg

    spec = DegradationSpec(kind="gaussian_blur", sigma_x=use_sigma, sigma_y=use_sigma, fg=use_fg, bg=use_bg)
    chars = "".join(dict.fromkeys(extra_chars)) if alphabet_name == "custom" else get_alphabet(alphabet_name, extra=extra_chars)
    if not chars:
        raise ValueError("No renderable characters in alphabet")
    lm = LanguageModel(lang="zh")
    uni = np.array([lm.unigram_logp(ch) for ch in chars], dtype=np.float32)
    c_to_i = {ch: idx for idx, ch in enumerate(chars)}
    bg_idx: dict[tuple[int, int], float] = {
        (c_to_i[p[0]], c_to_i[p[1]]): float(v) * 0.25
        for p, v in lm._zh_bigrams.items()
        if len(p) == 2 and p[0] in c_to_i and p[1] in c_to_i
    }

    step = max(2, min(4, int(round(use_sigma * 1.4))))
    contrast = max(1.0, abs(float(use_bg - use_fg)))
    alpha_full = (float(use_bg) - arr) / contrast if use_fg < use_bg else (arr - float(use_bg)) / contrast
    xs_rel = np.arange(0, w, step, dtype=np.int32)
    ys_rel = np.arange(0, h, step, dtype=np.int32)
    obs_sub = np.clip(alpha_full, 0.0, 1.0)[np.ix_(ys_rel, xs_rel)].astype(np.float32)[None]
    n_sub = max(1, int(obs_sub[0].size))

    sp, _adv_a, g2, _hg, _wg, by_g, xp_g = render_sprite_bank(
        font_path, float(use_size), chars, no_hint=False, backend=backend, blur_sigma=use_sigma
    )
    bm_w = max(4, int(round(use_sigma * 3.0)))
    sx0 = -int(round(use_x))
    br = int(round(use_base))
    if x is None or baseline is None:
        ds_l = (-4, -2, 0, 2, 4) if x is None else (0,)
        db_l = (-4, -2, 0, 2, 4) if baseline is None else (0,)
        j_sx = [sx0 + ds for ds in ds_l for _db in db_l]
        j_br = [br + db for _ds in ds_l for db in db_l]
        j_nc = [use_count] * len(j_sx)
        tots, _, _ = cjk_slot_batch(
            obs_sub, xs_rel, ys_rel, sp, by_g, xp_g, use_adv,
            np.array(j_sx, dtype=np.int32), np.array(j_br, dtype=np.int32), np.array(j_nc, dtype=np.int32),
            grad2=g2, model=MODEL_EXACT, pert_r=0, sigma_obs=0.04, sigma_pos=0.0, pen_n=0.0,
            box_mean_w=bm_w, k_slot=32,
        )
        bi = int(np.argmin(tots))
        sx0, br = j_sx[bi], j_br[bi]
        use_x, use_base = float(-sx0), float(br)

    eff_lm_w = float(lm_weight) * 2.0 * (0.005 ** 2)
    v_cands, phys_only_text, _unc, slot_costs = _decode_cjk_box_mean_final(
        obs_sub, xs_rel, ys_rel, sp, g2, by_g, xp_g,
        use_adv, sx0, br, use_count, chars, uni, bg_idx,
        model=MODEL_EXACT, sigma_obs=0.04, sigma_pos=0.0,
        eff_lm_w=eff_lm_w, uni_bias=0.5, box_mean_w=bm_w,
        k_slot=80, top_k=max(8, int(top_k), int(beam_width)),
    )
    beam_texts = [s for _, s in v_cands]
    if phys_only_text and phys_only_text not in beam_texts:
        beam_texts.append(phys_only_text)

    px = use_x - len(prefix) * use_adv
    clean_batch = np.stack(
        [
            render_line(
                prefix + s + suffix, font_path, size=use_size, width=w, height=h,
                x=px, baseline=use_base, advance=use_adv, fg=use_fg, bg=use_bg, backend=backend,
            )
            for s in beam_texts
        ],
        axis=0,
    )
    blur_batch = separable_gaussian_blur(clean_batch, use_sigma, use_sigma, bg=float(use_bg))
    rmses = np.sqrt(np.mean((blur_batch - arr[None, :, :]) ** 2, axis=(1, 2)))
    joint_objs = [
        float(rmses[k]) - (lm_weight * lm.score_sequence(beam_texts[k]) / max(1, use_count) if lm_weight > 0.0 else 0.0)
        for k in range(len(beam_texts))
    ]
    best_idx = int(np.argmin(joint_objs))
    best_text = beam_texts[best_idx]
    best_pred = blur_batch[best_idx]

    positions: list[PositionInfo] = []
    honest_chars: list[str] = []
    for i in range(use_count):
        sc_rmse = np.sqrt(np.maximum(0.0, slot_costs[i]) / n_sub) * contrast
        phys_ch, tied_best, local_gap, is_unc, cred95, top_list = calibrate_ties(
            sc_rmse, chars, margin=margin, min_gap=min_gap, is_log_lik=False
        )
        disp = "□" if is_unc else best_text[i]
        honest_chars.append(disp)
        positions.append(
            PositionInfo(
                index=i, best_char=best_text[i], phys_char=phys_ch, display_char=disp,
                tied_best=tied_best, local_gap=round(local_gap, 4), is_uncertain=is_unc,
                credible_set_95=cred95, top=top_list,
            )
        )

    metrics = score_residual(best_pred, arr)
    ranked = sorted(
        [
            CandidateResult(text=beam_texts[k], score=round(float(rmses[k]), 4), engine="unmosaic.cjk_blur", note=f"obj={joint_objs[k]:.4f}")
            for k in range(len(beam_texts))
        ],
        key=lambda c: c.score,
    )
    return RegionResult(
        region_id=1,
        box=RegionBox(x=0, y=0, w=w, h=h),
        spec=spec,
        engine="unmosaic.cjk_blur",
        best_text=best_text,
        phys_only_text=phys_only_text,
        honest_text="".join(honest_chars),
        metrics=metrics,
        positions=positions,
        candidates=ranked[:8],
        variants=get_variants(best_text),
        notes=[f"size={use_size}", f"sigma={use_sigma:.2f}", f"sub={step}", f"alphabet={len(chars)}"],
    )
