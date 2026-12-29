"""Stage 1: Per-region degradation probe (mosaic vs blur vs scatter) and bubble discovery."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from unmosaic.adapters.wechat_adapter import run_wechat_mosaic
from unmosaic.kernel import to_luma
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


def _block_flatness(arr: np.ndarray, bx: int, by: int, ox: int, oy: int, tol: float = 3.0) -> tuple[float, float]:
    """Return (flatness_ratio, bg_noise_std) for the given block grid."""
    h, w = arr.shape
    flat = 0
    total = 0
    block_stds: list[float] = []
    block_means: list[float] = []

    y_vals = list(range(oy, h, by))
    x_vals = list(range(ox, w, bx))
    for y0 in y_vals:
        y1 = min(h, y0 + by)
        for x0 in x_vals:
            x1 = min(w, x0 + bx)
            patch = arr[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            m = float(patch.mean())
            s = float(patch.std())
            block_means.append(m)
            block_stds.append(s)
            flat += int(np.count_nonzero(np.abs(patch - m) <= tol))
            total += patch.size

    ratio = float(flat) / max(1, total)
    bg_std = 0.0
    if block_stds:
        order = np.argsort(block_means)[::-1]
        top_bg = [block_stds[i] for i in order[: max(1, len(order) // 4)]]
        bg_std = float(np.median(top_bg))
    return ratio, bg_std


def probe_region_degradation(crop: np.ndarray) -> DegradationSpec:
    """Classify a cropped region into mosaic, jittered_mean, pixel_scatter, or gaussian_blur."""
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

    # Measure strict block flatness (tol=3.0) and relaxed flatness (tol=8.0 for noisy/JPEG mosaics)
    bxi, byi = max(2, int(round(bx))), max(2, int(round(by)))
    oxi, oyi = int(round(ox)) % bxi, int(round(oy)) % byi
    flat_strict, bg_std = _block_flatness(arr, bxi, byi, oxi, oyi, tol=3.0)
    flat_relax, _ = _block_flatness(arr, bxi, byi, oxi, oyi, tol=8.0)

    # Try square grid at min(bx, by) in case one axis landed on a harmonic
    if bxi != byi:
        sq = min(bxi, byi)
        sq_ox, sq_oy = int(round(ox)) % sq, int(round(oy)) % sq
        sq_flat, sq_bg = _block_flatness(arr, sq, sq, sq_ox, sq_oy, tol=3.0)
        sq_relax, _ = _block_flatness(arr, sq, sq, sq_ox, sq_oy, tol=8.0)
        if sq_flat > flat_strict + 0.01 or (abs(sq_flat - flat_strict) <= 0.01 and sq_flat >= 0.90):
            bx, by, ox, oy = float(sq), float(sq), float(sq_ox), float(sq_oy)
            flat_strict, bg_std, flat_relax = sq_flat, sq_bg, sq_relax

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

    bg = int(round(float(np.clip(np.percentile(arr, 98), 220.0, 255.0)))) if float(np.median(arr)) >= 127.0 else int(round(float(np.clip(np.percentile(arr, 2), 0.0, 40.0))))
    fg = 0 if bg >= 127 else 255

    # Case 1: Periodic flat blocks -> mosaic (or noisy jittered_mean)
    if (flat_strict >= 0.72 and max(sx_score, sy_score) >= 1.6) or (flat_relax >= 0.85 and max(sx_score, sy_score) >= 2.0):
        kind = "jittered_mean" if bg_std > 1.8 else "mean_srgb"
        return DegradationSpec(
            kind=kind,
            block_x=float(int(round(bx))),
            block_y=float(int(round(by))),
            offset_x=float(int(round(ox)) % max(1, int(round(bx)))),
            offset_y=float(int(round(oy)) % max(1, int(round(by)))),
            noise_std=round(bg_std, 2),
            jitter_radius=2.0 if kind == "jittered_mean" else 0.0,
            fg=fg,
            bg=bg,
        )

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


def detect_regions(
    image_path: Path,
    *,
    rect: tuple[int, int, int, int] | None = None,
    scan_all: bool = False,
    mode_override: str = "auto",
) -> list[tuple[RegionBox, DegradationSpec, dict[str, Any]]]:
    """Locate candidate redaction regions and attach per-region DegradationSpec probes."""
    img = to_luma(np.asarray(Image.open(image_path).convert("RGB")))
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
            spec.kind = mode_override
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
        spec = probe_region_degradation(img)
        if mode_override not in ("auto", "mosaic"):
            spec.kind = mode_override
        full_box = RegionBox(x=0, y=0, w=w, h=h)
        if not regions:
            regions.append((full_box, spec, {}))
        elif scan_all:
            # Avoid adding duplicate full-image region if a bubble already spans >80% of the image
            max_area = max(r[0].w * r[0].h for r in regions)
            if max_area < 0.8 * (w * h):
                regions.append((full_box, spec, {}))

    return regions
