"""Two-pass vectorized single-line CJK Gaussian blur decoder + fixed-context tie audit."""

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
from unmosaic.lm import LanguageModel
from unmosaic.raster import build_glyph_bank, get_alphabet, get_variants, render_line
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
    # Do NOT take 5th/95th percentile of a heavily blurred image as fg:
    # Gaussian blur lifts stroke cores toward bg. Infer polarity from median instead.
    if median >= 127.0:
        bg = int(round(float(np.clip(np.percentile(arr, 98), 220.0, 255.0))))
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
        # Estimate blur sigma from the steepest horizontal edge gradient relative to contrast.
        gx = np.abs(np.diff(arr[y0:y1, :], axis=1))
        max_g = float(gx.max()) if gx.size else 1.0
        contrast = max(1.0, abs(float(bg - fg)))
        # For a step edge blurred by Gaussian sigma, peak gradient ≈ contrast / (sqrt(2*pi) * sigma).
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
    """Decode a single-line CJK Gaussian-blurred image with full-line re-blurring and tie audit."""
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

    spec = DegradationSpec(
        kind="gaussian_blur",
        sigma_x=use_sigma,
        sigma_y=use_sigma,
        fg=use_fg,
        bg=use_bg,
    )
    chars = "".join(dict.fromkeys(extra_chars)) if alphabet_name == "custom" else get_alphabet(alphabet_name, extra=extra_chars)
    lm = LanguageModel(lang="zh")

    # Build padded glyph bank once and blur each glyph in a single vectorized pass per chunk
    pad = max(4, math.ceil(3.0 * use_sigma) + 2)
    cell_w = max(8, int(math.ceil(use_adv)) + 2 * pad)
    kept, raw_bank = build_glyph_bank(
        chars,
        font_path,
        size=use_size,
        cell_w=cell_w,
        cell_h=h,
        x_off=float(pad),
        baseline=use_base,
        fg=use_fg,
        bg=use_bg,
        backend=backend,
        use_cache=(alphabet_name != "custom"),
    )
    n_chars = len(kept)
    if n_chars == 0:
        raise ValueError("No renderable characters in alphabet")

    # Pass 1: score each slot's interior (least neighbor bleed) against pre-blurred glyph bank
    chunk_size = 2048
    phys_chars: list[str] = []
    slot_topk: list[list[tuple[str, float]]] = []

    # Pre-blur chunks and score all slots without storing duplicate giant blurred arrays
    slot_scores = np.empty((use_count, n_chars), dtype=np.float32)
    # Interior window for Pass 1 shrinks inward slightly to minimize cross-glyph bleed
    inset = min(use_adv * 0.12, max(0.0, use_sigma * 0.7))

    for start in range(0, n_chars, chunk_size):
        end = min(n_chars, start + chunk_size)
        blurred_chunk = separable_gaussian_blur(raw_bank[start:end], use_sigma, use_sigma, bg=float(use_bg))
        for i in range(use_count):
            gx0 = int(round(use_x + i * use_adv + inset))
            gx1 = int(round(use_x + (i + 1) * use_adv - inset))
            gx0 = max(0, min(w - 1, gx0))
            gx1 = max(gx0 + 1, min(w, gx1))
            # Corresponding range inside the padded glyph cell (where glyph starts at x_off=pad)
            cx0 = int(round(pad + inset))
            cx1 = cx0 + (gx1 - gx0)
            if cx1 > cell_w:
                cx1 = cell_w
                gx1 = gx0 + (cx1 - cx0)
            diff = blurred_chunk[:, :, cx0:cx1] - arr[None, :, gx0:gx1]
            slot_scores[i, start:end] = np.sqrt(np.mean(diff * diff, axis=(1, 2)))

    for i in range(use_count):
        order = np.argsort(slot_scores[i])
        phys_chars.append(kept[int(order[0])])
        slot_topk.append([(kept[int(idx)], float(slot_scores[i, idx])) for idx in order[: min(top_k, n_chars)]])

    phys_only_text = "".join(phys_chars)

    # Pass 2: Beam search with exact full-line Gaussian re-blurring (models neighbor bleed exactly)
    beams: list[tuple[float, str]] = [(0.0, "")]
    for i in range(use_count):
        cands_i = slot_topk[i][: min(top_k, max(8, beam_width))]
        expanded: list[tuple[float, str]] = []
        for prev_obj, pref in beams:
            for ch, ch_rmse in cands_i:
                seq = pref + ch
                lm_pen = -lm_weight * lm.score_sequence(seq) if lm_weight > 0.0 else 0.0
                # Incremental heuristic estimate before exact batch re-blurring
                base_err = sum(dict(slot_topk[j]).get(seq[j], 100.0) for j in range(len(seq))) / len(seq)
                expanded.append((base_err + lm_pen, seq))
        expanded.sort(key=lambda item: item[0])
        beams = expanded[:beam_width]

    beam_texts = [seq for _, seq in beams]
    if phys_only_text not in beam_texts:
        beam_texts.append(phys_only_text)

    px = use_x - len(prefix) * use_adv
    clean_batch = np.stack(
        [
            render_line(
                prefix + s + suffix,
                font_path,
                size=use_size,
                width=w,
                height=h,
                x=px,
                baseline=use_base,
                advance=use_adv,
                fg=use_fg,
                bg=use_bg,
                backend=backend,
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

    # Pass 3: Fixed-context full-alphabet single-slot tie audit across [slot - 3σ, slot + adv + 3σ]
    positions: list[PositionInfo] = []
    honest_chars: list[str] = []
    for i in range(use_count):
        ctx_list = list(prefix + best_text + suffix)
        ctx_list[len(prefix) + i] = " "
        ctx_clean = render_line(
            "".join(ctx_list),
            font_path,
            size=use_size,
            width=w,
            height=h,
            x=px,
            baseline=use_base,
            advance=use_adv,
            fg=use_fg,
            bg=use_bg,
            backend=backend,
        )
        ctx_blur = separable_gaussian_blur(ctx_clean, use_sigma, use_sigma, bg=float(use_bg))
        sx_f = use_x + i * use_adv
        wx0 = max(0, int(math.floor(sx_f - pad)))
        wx1 = min(w, int(math.ceil(sx_f + use_adv + pad)))
        ww = wx1 - wx0
        # Align padded glyph cell (glyph at x_off=pad) onto window [wx0, wx1]
        insert_x = int(round(sx_f - wx0 - pad))
        src_x0 = max(0, -insert_x)
        dst_x0 = max(0, insert_x)
        copy_w = min(cell_w - src_x0, ww - dst_x0)

        local_bg = ctx_blur[:, wx0:wx1]
        local_tgt = arr[:, wx0:wx1]
        scores = np.empty(n_chars, dtype=np.float32)
        bg_f = float(use_bg)
        for start in range(0, n_chars, chunk_size):
            end = min(n_chars, start + chunk_size)
            blurred_chunk = separable_gaussian_blur(raw_bank[start:end], use_sigma, use_sigma, bg=bg_f)
            # Linearity of Gaussian blur lets us superpose each glyph's delta onto ctx_blur in O(1)!
            pred_win = np.broadcast_to(local_bg[None, :, :], (end - start, h, ww)).copy()
            if copy_w > 0:
                delta = blurred_chunk[:, :, src_x0 : src_x0 + copy_w] - bg_f
                pred_win[:, :, dst_x0 : dst_x0 + copy_w] = np.clip(
                    pred_win[:, :, dst_x0 : dst_x0 + copy_w] + delta,
                    0.0,
                    255.0,
                )
            diff = pred_win - local_tgt[None, :, :]
            scores[start:end] = np.sqrt(np.mean(diff * diff, axis=(1, 2)))

        phys_ch, tied_best, local_gap, is_unc, cred95, top_list = calibrate_ties(
            scores, kept, margin=margin, min_gap=min_gap, is_log_lik=False
        )
        disp = "□" if is_unc else best_text[i]
        honest_chars.append(disp)
        positions.append(
            PositionInfo(
                index=i,
                best_char=best_text[i],
                phys_char=phys_ch,
                display_char=disp,
                tied_best=tied_best,
                local_gap=round(local_gap, 4),
                is_uncertain=is_unc,
                credible_set_95=cred95,
                top=top_list,
            )
        )

    metrics = score_residual(best_pred, arr)
    ranked = sorted(
        [
            CandidateResult(
                text=beam_texts[k],
                score=round(float(rmses[k]), 4),
                engine="unmosaic.cjk_blur",
                note=f"obj={joint_objs[k]:.4f}",
            )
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
        notes=[f"size={use_size}", f"sigma={use_sigma:.2f}", f"alphabet={len(kept)}"],
    )
