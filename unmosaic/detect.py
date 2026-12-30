"""Stage 1: Per-region degradation probe (mosaic vs blur vs scatter) and bubble discovery."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from unmosaic.adapters.wechat_adapter import run_wechat_mosaic
from unmosaic.kernel import block_boxes, to_luma
from unmosaic.schema import DegradationSpec, RegionBox


def _estimate_block_axis(profile: np.ndarray, min_b: int = 3, max_b: int = 40) -> tuple[float, float, float]:
    """Detect periodic block boundary step size and offset from a 1D axis gradient profile.

    Returns (block_size, offset, sharpness_score).
    """
    n = profile.size
    if n < min_b * 2:
        return 8.0, 0.0, 0.0
    max_b = min(max_b, n // 2)
    best_b = 8
    best_off = 0
    best_score = 0.0
    global_mean = float(np.mean(profile)) + 1e-6
    total_energy = float(np.sum(profile)) + 1e-6

    for b in range(min_b, max_b + 1):
        # Capture-weighted concentration rejects both harmonics (low capture) and sub-harmonics (low concentration).
        for off in range(b):
            idxs = np.arange(off + b - 1, n, b)
            if idxs.size < 2:
                continue
            capture = float(np.sum(profile[idxs])) / total_energy
            concentration = float(np.mean(profile[idxs])) / global_mean
            score = capture * concentration
            if score > best_score + 1e-6:
                best_score = score
                best_b = b
                best_off = off
    return float(best_b), float(best_off), float(best_score)


def _refine_float_period(profile: np.ndarray, approx_b: float, approx_off: float) -> tuple[float, float]:
    """Refine integer block period and phase via linear regression on strong gradient peaks."""
    if profile.size < 8 or approx_b < 3.0:
        return approx_b, approx_off
    thresh = float(profile.max()) * 0.12
    if thresh <= 1e-6:
        return approx_b, approx_off
    peaks = [
        i
        for i in range(1, profile.size - 1)
        if profile[i] > thresh and profile[i] >= profile[i - 1] and profile[i] >= profile[i + 1]
    ]
    if len(peaks) < 4:
        return approx_b, approx_off
    # Keep peaks close to the integer grid boundary (np.diff index i sits between i and i+1).
    aligned = []
    for p in peaks:
        dist = ((p + 1.0) - approx_off) % approx_b
        dist = min(dist, approx_b - dist)
        if dist <= 0.35 * approx_b:
            aligned.append(float(p))
    if len(aligned) < 4:
        return approx_b, approx_off
    arr_p = np.array(aligned, dtype=np.float64)
    ks = np.round((arr_p - arr_p[0]) / approx_b)
    if float(ks.max() - ks.min()) < 4.0:
        return approx_b, approx_off
    b_fit, p0_fit = np.polyfit(ks, arr_p, 1)
    resid = float(np.max(np.abs(arr_p - (b_fit * ks + p0_fit))))
    if resid < 0.65 and abs(b_fit - approx_b) < 0.85 and b_fit >= 3.0:
        return float(b_fit), float((p0_fit + 1.0) % b_fit)
    return approx_b, approx_off


def _block_flatness(
    arr: np.ndarray,
    bx: float,
    by: float,
    ox: float,
    oy: float,
    tol: float = 3.0,
) -> tuple[float, float, np.ndarray]:
    """Return (flatness_ratio, bg_noise_std, block_means) for a possibly fractional block grid."""
    h, w = arr.shape
    spec = DegradationSpec(kind="mean_srgb", block_x=float(bx), block_y=float(by), offset_x=float(ox) % float(bx), offset_y=float(oy) % float(by))
    boxes = block_boxes(h, w, spec)
    flat = 0
    total = 0
    block_stds: list[float] = []
    block_means: list[float] = []

    for y0, y1, x0, x1 in boxes:
        patch = arr[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        bh, bw = patch.shape
        # Use interior pixels when available so 1px rescaled border blending doesn't inflate bg_std.
        core = patch[1:-1, 1:-1] if (bh >= 4 and bw >= 4) else patch
        m = float(core.mean())
        s = float(core.std())
        block_means.append(m)
        block_stds.append(s)
        flat += int(np.count_nonzero(np.abs(core - m) <= tol))
        total += core.size

    ratio = float(flat) / max(1, total)
    means_arr = np.array(block_means, dtype=np.float32)
    bg_std = 0.0
    if block_stds:
        bg_luma = float(np.median(means_arr))
        # Select blocks closest to median background luma rather than extreme border pixels
        order = np.argsort(np.abs(means_arr - bg_luma))
        top_bg = [block_stds[int(i)] for i in order[: max(1, len(order) // 2)]]
        bg_std = float(np.median(top_bg))
    return ratio, bg_std, means_arr


def probe_region_degradation(crop: np.ndarray) -> DegradationSpec:
    """Classify a cropped region into mean/point/stochastic mosaic, pixel_scatter, or gaussian_blur."""
    arr = to_luma(crop)
    h, w = arr.shape
    if h < 6 or w < 6:
        return DegradationSpec(kind="mean_srgb", block_x=4.0, block_y=4.0)

    gx = np.abs(np.diff(arr, axis=1))
    gy = np.abs(np.diff(arr, axis=0))
    px = gx.mean(axis=0)
    py = gy.mean(axis=1)

    bx, ox, sx_score = _estimate_block_axis(px, min_b=3, max_b=min(36, max(4, w // 2)))
    by, oy, sy_score = _estimate_block_axis(py, min_b=3, max_b=min(36, max(4, h // 2)))

    # If one axis is cleanly detected and the other is flat (e.g. uniform), align them
    if sx_score > 2.2 and sy_score < 1.5:
        by, oy = bx, 0.0
    elif sy_score > 2.2 and sx_score < 1.5:
        bx, ox = by, 0.0

    # Refine to exact fractional period (handles rescaled screenshots without cumulative drift)
    bx_f, ox_f = _refine_float_period(px, bx, ox)
    by_f, oy_f = _refine_float_period(py, by, oy)
    bx, ox = bx_f, ox_f
    by, oy = by_f, oy_f

    # If square float grid is almost equal on both axes, preserve exact fitted floats
    flat_strict, bg_std, block_means = _block_flatness(arr, bx, by, ox % bx, oy % by, tol=3.0)
    flat_relax, _, _ = _block_flatness(arr, bx, by, ox % bx, oy % by, tol=8.0)

    # Try square grid at min(bx, by) only when axes genuinely disagree (one may be a harmonic)
    if abs(bx - by) >= 0.5:
        sq = min(bx, by)
        sq_ox, sq_oy = ox % sq, oy % sq
        sq_flat, sq_bg, sq_means = _block_flatness(arr, sq, sq, sq_ox, sq_oy, tol=3.0)
        sq_relax, _, _ = _block_flatness(arr, sq, sq, sq_ox, sq_oy, tol=8.0)
        if sq_flat > flat_strict + 0.01 or (abs(sq_flat - flat_strict) <= 0.01 and sq_flat >= 0.90):
            bx, by, ox, oy = sq, sq, sq_ox, sq_oy
            flat_strict, bg_std, flat_relax, block_means = sq_flat, sq_bg, sq_relax, sq_means

    # Local high-frequency salt-and-pepper metric to separate pixel_scatter from Gaussian blur
    ink_diff = np.abs(arr - float(np.median(arr)))
    ink_mask = ink_diff > 15.0
    if np.any(ink_mask):
        gx_pad = np.pad(gx, ((0, 0), (0, 1)))
        gy_pad = np.pad(gy, ((0, 1), (0, 0)))
        tv_ink = float(np.mean((gx_pad + gy_pad)[ink_mask]))
        contrast = max(1.0, float(np.percentile(arr, 98) - np.percentile(arr, 2)))
        tv_ratio = tv_ink / contrast
    else:
        tv_ratio = 0.0

    # Case 1: Periodic flat blocks -> point_sample / stochastic_point / mean_srgb / jittered_mean
    if (flat_strict >= 0.72 and max(sx_score, sy_score) >= 1.6) or (flat_relax >= 0.85 and max(sx_score, sy_score) >= 2.0):
        # Use block-mean fg/bg for periodic mosaics so colored chat bubbles (e.g. WeChat green bg ~194.5) are exact.
        if block_means.size > 0:
            bg_luma = float(np.clip(np.median(block_means), 0.0, 255.0))
            min_luma = float(np.min(block_means))
            max_luma = float(np.max(block_means))
        else:
            bg_luma = float(np.median(arr))
            min_luma = float(np.min(arr))
            max_luma = float(np.max(arr))
        dark_on_light = bg_luma >= 127.0 or (bg_luma - min_luma) >= (max_luma - bg_luma)
        if dark_on_light:
            bg = int(round(bg_luma))
            fg = int(round(min_luma)) if (bg_luma - min_luma) >= 60.0 else 0
        else:
            bg = int(round(bg_luma))
            fg = int(round(max_luma)) if (max_luma - bg_luma) >= 60.0 else 255

        ink_thresh = max(18.0, abs(float(bg - fg)) * 0.12)
        inked = block_means[np.abs(block_means - bg_luma) > ink_thresh]
        # True point-sampling on crisp text produces near-pure fg blocks (e.g. luma <= 35 for black ink),
        # unlike block-average mosaics where strokes dilute into mid-grays.
        true_fg = 0.0 if dark_on_light else 255.0
        extreme_tol = 38.0
        extreme_ratio = float(np.mean(np.abs(inked - true_fg) <= extreme_tol)) if inked.size > 0 else 0.0
        if inked.size >= 4 and abs(bg_luma - true_fg) >= 120.0 and extreme_ratio >= 0.35:
            kind = "stochastic_point" if bg_std > 2.5 else "point_sample"
        else:
            kind = "jittered_mean" if bg_std > 1.8 else "mean_srgb"
        return DegradationSpec(
            kind=kind,
            block_x=round(float(bx), 4),
            block_y=round(float(by), 4),
            offset_x=round(float(ox) % float(bx), 4),
            offset_y=round(float(oy) % float(by), 4),
            noise_std=round(bg_std, 2),
            jitter_radius=2.0 if kind == "jittered_mean" else 0.0,
            fg=fg,
            bg=bg,
        )

    # For non-mosaic degradations (pixel_scatter / gaussian_blur), infer polarity from median
    # instead of block means (blur lifts stroke cores toward bg).
    bg = int(round(float(np.clip(np.percentile(arr, 98), 220.0, 255.0)))) if float(np.median(arr)) >= 127.0 else int(round(float(np.clip(np.percentile(arr, 2), 0.0, 40.0))))
    fg = 0 if bg >= 127 else 255

    # Case 2: Non-grid high-frequency scattered pixels (frosted glass)
    if tv_ratio >= 0.52 and flat_strict < 0.60:
        return DegradationSpec(
            kind="pixel_scatter",
            block_x=8.0,
            block_y=8.0,
            scatter_radius=3,
            fg=fg,
            bg=bg,
        )

    # Case 3: Smooth low-pass transition -> Gaussian blur
    contrast = max(1.0, float(np.percentile(arr, 98) - np.percentile(arr, 2)))
    max_g = float(max(gx.max() if gx.size else 1.0, gy.max() if gy.size else 1.0))
    est_sigma = float(np.clip(contrast / (math.sqrt(2.0 * math.pi) * max(1.0, max_g)), 0.8, 6.0))
    est_sigma = round(est_sigma * 2.0) / 2.0
    return DegradationSpec(
        kind="gaussian_blur",
        sigma_x=est_sigma,
        sigma_y=est_sigma,
        fg=fg,
        bg=bg,
    )


def find_bubble_interior(rgb: np.ndarray) -> RegionBox | None:
    """Detect a colored chat bubble embedded in a uniform outer border and return its inset box."""
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return None
    h, w = rgb.shape[:2]
    if h < 48 or w < 96:
        return None
    arr = rgb[..., :3].astype(np.float32)
    top_strip = arr[:4, :, :].reshape(-1, 3)
    left_strip = arr[:, :4, :].reshape(-1, 3)
    border_rgb = np.median(np.concatenate([top_strip, left_strip], axis=0), axis=0)
    center = arr[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4, :].reshape(-1, 3)
    interior_rgb = np.median(center, axis=0)
    color_diff = float(np.max(np.abs(border_rgb - interior_rgb)))
    interior_chroma = float(np.max(interior_rgb) - np.min(interior_rgb))
    # Require either distinct tinted bubble color (e.g. WeChat green/blue) or strong uniform solid box
    if color_diff <= 24.0:
        return None
    mask = np.max(np.abs(arr - interior_rgb[None, None, :]), axis=2) < 28.0
    coverage = float(np.mean(mask))
    if coverage < 0.45 or (interior_chroma < 12.0 and coverage < 0.55):
        return None
    ys, xs = np.where(mask)
    x0 = int(xs.min()) + 2
    x1 = int(xs.max()) - 1
    y0 = int(ys.min()) + 2
    y1 = int(ys.max()) - 1
    if x1 - x0 < 32 or y1 - y0 < 24:
        return None
    return RegionBox(x=x0, y=y0, w=x1 - x0, h=y1 - y0)


def split_text_lines(
    luma_crop: np.ndarray,
    spec: DegradationSpec,
    origin_x: int = 0,
    origin_y: int = 0,
) -> list[tuple[RegionBox, DegradationSpec]]:
    """Split a multi-line mosaic crop into per-line boxes with phase-shifted float grid specs."""
    h, w = luma_crop.shape
    thresh = max(18.0, abs(float(spec.bg - spec.fg)) * 0.12)
    row_active = np.any(np.abs(luma_crop - float(spec.bg)) > thresh, axis=1)
    if not np.any(row_active):
        return [(RegionBox(x=origin_x, y=origin_y, w=w, h=h), spec)]

    runs: list[list[int]] = []
    in_run = False
    start = 0
    for y in range(h):
        if row_active[y] and not in_run:
            start = y
            in_run = True
        elif not row_active[y] and in_run:
            runs.append([start, y])
            in_run = False
    if in_run:
        runs.append([start, h])

    merge_gap = max(10, int(round(spec.block_y * 1.1)))
    merged: list[list[int]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < merge_gap:
            merged[-1][1] = r[1]
        else:
            merged.append([r[0], r[1]])

    min_h = max(6, int(round(spec.block_y * 0.6)))
    merged = [r for r in merged if r[1] - r[0] >= min_h]
    if len(merged) <= 1:
        return [(RegionBox(x=origin_x, y=origin_y, w=w, h=h), spec)]

    pad_y = max(8, int(round(spec.block_y * 0.8)))
    pad_x = max(8, int(round(spec.block_x * 0.8)))
    out: list[tuple[RegionBox, DegradationSpec]] = []
    for ry0, ry1 in merged:
        band = luma_crop[ry0:ry1, :]
        col_active = np.any(np.abs(band - float(spec.bg)) > thresh, axis=0)
        xs = np.where(col_active)[0]
        if xs.size == 0:
            continue
        lx0 = max(0, int(xs[0]) - pad_x)
        lx1 = min(w, int(xs[-1]) + 1 + pad_x)
        ly0 = max(0, ry0 - pad_y)
        ly1 = min(h, ry1 + pad_y)
        line_spec = DegradationSpec(
            kind=spec.kind,
            block_x=spec.block_x,
            block_y=spec.block_y,
            offset_x=round((float(spec.offset_x) - float(lx0)) % float(spec.block_x), 4),
            offset_y=round((float(spec.offset_y) - float(ly0)) % float(spec.block_y), 4),
            sample_dx=spec.sample_dx,
            sample_dy=spec.sample_dy,
            sigma_x=spec.sigma_x,
            sigma_y=spec.sigma_y,
            jitter_radius=spec.jitter_radius,
            scatter_radius=spec.scatter_radius,
            noise_std=spec.noise_std,
            dither_bound=spec.dither_bound,
            scale_x=spec.scale_x,
            scale_y=spec.scale_y,
            resize_interp=spec.resize_interp,
            colorspace=spec.colorspace,
            fg=spec.fg,
            bg=spec.bg,
        )
        out.append((RegionBox(x=origin_x + lx0, y=origin_y + ly0, w=lx1 - lx0, h=ly1 - ly0), line_spec))
    return out if out else [(RegionBox(x=origin_x, y=origin_y, w=w, h=h), spec)]


def detect_regions(
    image_path: Path,
    *,
    rect: tuple[int, int, int, int] | None = None,
    scan_all: bool = False,
    mode_override: str = "auto",
) -> list[tuple[RegionBox, DegradationSpec, dict[str, Any]]]:
    """Locate candidate redaction regions and attach per-region DegradationSpec probes."""
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    img = to_luma(rgb)
    h, w = img.shape

    if rect is not None:
        rx, ry, rw, rh = rect
        rx = max(0, min(w - 1, int(rx)))
        ry = max(0, min(h - 1, int(ry)))
        rw = max(1, min(w - rx, int(rw)))
        rh = max(1, min(h - ry, int(rh)))
        crop = img[ry : ry + rh, rx : rx + rw]
        spec = probe_region_degradation(crop)
        if mode_override not in ("auto", "mosaic"):
            spec.kind = "gaussian_blur" if mode_override == "blur" else mode_override
        return [(RegionBox(x=rx, y=ry, w=rw, h=rh), spec, {})]

    regions: list[tuple[RegionBox, DegradationSpec, dict[str, Any]]] = []
    # Run wechat-mosaic bubble/card discovery when mode allows
    if mode_override in ("auto", "mosaic", "red"):
        wm = run_wechat_mosaic(image_path, mode=("red" if mode_override == "red" else "auto"))
        if wm.get("ok") and wm.get("rows"):
            for row in wm["rows"]:
                # Only treat a row as a matched Chinese bubble when wechat-mosaic produced candidate text.
                if not row.get("text") or row.get("status") in ("unmatched", "error"):
                    continue
                bx, by, bw, bh = row.get("box", [0, 0, w, h])
                x0 = max(0, min(w - 1, int(bx)))
                y0 = max(0, min(h - 1, int(by)))
                cw = max(1, min(w - x0, int(bw)))
                ch = max(1, min(h - y0, int(bh)))
                crop = img[y0 : y0 + ch, x0 : x0 + cw]
                spec = probe_region_degradation(crop)
                grid = row.get("grid") or {}
                if grid.get("block"):
                    spec.block_x = float(grid["block"])
                    spec.block_y = float(grid.get("blockY", grid["block"]))
                if spec.kind == "gaussian_blur" and row.get("status") in ("ok", "close"):
                    spec.kind = "mean_srgb"
                regions.append((RegionBox(x=x0, y=y0, w=cw, h=ch), spec, row))

    if not regions or scan_all:
        bubble_box = find_bubble_interior(rgb)
        if bubble_box is not None:
            work_crop = img[bubble_box.y : bubble_box.y + bubble_box.h, bubble_box.x : bubble_box.x + bubble_box.w]
            ox0, oy0 = bubble_box.x, bubble_box.y
        else:
            work_crop = img
            ox0, oy0 = 0, 0
        spec = probe_region_degradation(work_crop)
        if mode_override not in ("auto", "mosaic"):
            spec.kind = "gaussian_blur" if mode_override == "blur" else mode_override
        lines = split_text_lines(work_crop, spec, origin_x=ox0, origin_y=oy0)
        if not regions:
            for lbox, lspec in lines:
                regions.append((lbox, lspec, {"bubble_cropped": bubble_box is not None}))
        elif scan_all:
            max_area = max(r[0].w * r[0].h for r in regions)
            if max_area < 0.8 * (w * h):
                for lbox, lspec in lines:
                    regions.append((lbox, lspec, {"bubble_cropped": bubble_box is not None}))

    return regions
