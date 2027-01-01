"""Alternating/uniform native block-grid inversion and cross-bubble calibration grouping."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from unmosaic.schema import DegradationSpec, RegionBox

ALTERNATING_PAIRS: tuple[tuple[int, int], ...] = ((8, 9), (9, 10), (15, 16), (16, 18))
UNIFORM_NATIVES: tuple[int, ...] = (8, 9, 10, 12, 16, 18)


@dataclass
class NativeGrid:
    obs_alphas: list[np.ndarray]
    xs_rel: np.ndarray
    ys_rel: np.ndarray
    xs_nat: np.ndarray
    ys_nat: np.ndarray
    scale_x: float
    scale_y: float
    b_lo: int
    b_hi: int
    is_alternating: bool
    edge_resid: float
    label: str


def measure_peak_centroids(profile: np.ndarray) -> np.ndarray:
    """Return energy-weighted subpixel centroids of contiguous gradient runs > 0.12 * max."""
    prof = np.asarray(profile, dtype=np.float64)
    if prof.size < 3:
        return np.zeros(0, dtype=np.float64)
    mx = float(prof.max())
    if mx <= 1e-6:
        return np.zeros(0, dtype=np.float64)
    above = np.where(prof > 0.12 * mx)[0]
    if above.size == 0:
        return np.zeros(0, dtype=np.float64)
    groups = np.split(above, np.where(np.diff(above) > 1)[0] + 1)
    peaks: list[float] = []
    for grp in groups:
        if grp.size <= 3:
            w = prof[grp]
            peaks.append(float(np.sum(grp * w) / max(1e-6, float(np.sum(w)))))
        else:
            p_loc = int(grp[int(np.argmax(prof[grp]))])
            lo, hi = max(int(grp[0]), p_loc - 1), min(int(grp[-1]) + 1, p_loc + 2)
            sl = np.arange(lo, hi, dtype=np.int64)
            w = prof[sl]
            peaks.append(float(np.sum(sl * w) / max(1e-6, float(np.sum(w)))))
    return np.asarray(peaks, dtype=np.float64)


def _uniform_centers(length: int, b: float, off: float) -> np.ndarray:
    cs: list[float] = []
    k = -1
    while True:
        x0 = off + k * b
        xc = x0 + 0.5 * b
        if xc >= length - 1:
            break
        if xc >= 1 and x0 + b > 0:
            cs.append(xc)
        k += 1
    return np.asarray(cs, dtype=np.float64)


def estimate_neutral_ink_rgb(
    rgb_samples: np.ndarray,
    *,
    dark_on_light: bool | None = None,
    linear: bool = False,
) -> tuple[np.ndarray, int, float | None, bool]:
    """Closed-form neutral-ink estimate from tinted-bubble RGB samples.

    Solves (R,G,B) = (1 - a)*bg + a*(f,f,f) via channel slope r = d_lo / d_hi,
    yielding f = (bg_lo - r * bg_hi) / (1 - r). Returns (bg_rgb, best_ch, fg_est, dark_on_light).
    """
    pts = np.asarray(rgb_samples, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] == 0:
        return np.array([255.0, 255.0, 255.0], dtype=np.float32), 1, None, True
    spans = np.array([float(np.percentile(pts[:, c], 99) - np.percentile(pts[:, c], 1)) for c in range(3)])
    if float(spans.max()) < 12.0:
        spans = np.array([float(pts[:, c].max() - pts[:, c].min()) for c in range(3)])
    best_ch = int(np.argmax(spans))
    ch_vals = pts[:, best_ch]
    med_v = float(np.median(ch_vals))
    min_v = float(ch_vals.min())
    max_v = float(ch_vals.max())
    if dark_on_light is None:
        dark_on_light = med_v >= 127.0 or (med_v - min_v) >= (max_v - med_v)

    if dark_on_light:
        bg_mask = ch_vals >= float(np.percentile(ch_vals, 80))
    else:
        bg_mask = ch_vals <= float(np.percentile(ch_vals, 20))
    bg_rgb = np.median(pts[bg_mask] if np.any(bg_mask) else pts, axis=0).astype(np.float32)

    c_lo = max((c for c in range(3) if c != best_ch), key=lambda c: abs(float(bg_rgb[c] - bg_rgb[best_ch])))
    fg_est: float | None = None
    if linear:
        pts_w = np.power(np.clip(pts, 0.0, 255.0) / 255.0, 2.2) * 255.0
        bg_w = np.power(np.clip(bg_rgb, 0.0, 255.0) / 255.0, 2.2) * 255.0
    else:
        pts_w = pts
        bg_w = bg_rgb
    min_w = float(pts_w[:, best_ch].min())
    max_w = float(pts_w[:, best_ch].max())
    if abs(float(bg_w[best_ch] - bg_w[c_lo])) >= 18.0:
        if dark_on_light:
            d_hi = bg_w[best_ch] - pts_w[:, best_ch]
            d_lo = bg_w[c_lo] - pts_w[:, c_lo]
        else:
            d_hi = pts_w[:, best_ch] - bg_w[best_ch]
            d_lo = pts_w[:, c_lo] - bg_w[c_lo]
        d_hi_max = float(np.max(d_hi))
        if d_hi_max >= 12.0:
            ink_mask = d_hi >= max(12.0, 0.25 * d_hi_max)
            if int(np.count_nonzero(ink_mask)) >= 3:
                dh = d_hi[ink_mask].astype(np.float64)
                dl = d_lo[ink_mask].astype(np.float64)
                denom_r = float(np.sum(dh * dh))
                if denom_r > 1e-6:
                    r = float(np.sum(dh * dl) / denom_r)
                    if abs(1.0 - r) >= 0.08:
                        f_raw = (float(bg_w[c_lo]) - r * float(bg_w[best_ch])) / (1.0 - r)
                        f_w: float | None = None
                        if dark_on_light and -15.0 <= f_raw <= min_w + 15.0:
                            f_w = float(np.clip(f_raw, 0.0, min_w))
                        elif (not dark_on_light) and max_w - 15.0 <= f_raw <= 270.0:
                            f_w = float(np.clip(f_raw, max_w, 255.0))
                        if f_w is not None:
                            fg_est = float(((f_w / 255.0) ** (1.0 / 2.2)) * 255.0) if linear else f_w
    return bg_rgb, best_ch, fg_est, bool(dark_on_light)


def _sample_active_alpha_at_centers(
    arrs: list[np.ndarray],
    spec: DegradationSpec,
    xs_c: np.ndarray,
    ys_c: np.ndarray,
) -> tuple[list[np.ndarray], int, int, int, int]:
    """Sample dominant-channel median alphas at given (xs_c, ys_c) and crop to active ink."""
    a0 = np.asarray(arrs[0], dtype=np.float32)
    h, w = a0.shape[:2]
    is_scatter = spec.kind == "pixel_scatter"
    is_rgb = a0.ndim == 3 and a0.shape[2] >= 3
    if xs_c.size == 0 or ys_c.size == 0:
        return [np.zeros((1, 1), dtype=np.float32) for _ in arrs], 0, 1, 0, 1

    half = 0 if is_scatter else (1 if min(float(spec.block_x), float(spec.block_y)) < 9.0 else 2)
    raw_rgb_grids: list[np.ndarray] = []
    raw_gray_grids: list[np.ndarray] = []
    for raw_a in arrs:
        arr = np.asarray(raw_a, dtype=np.float32)
        if is_rgb:
            rgb_g = np.zeros((ys_c.size, xs_c.size, 3), dtype=np.float32)
            for ri, yc in enumerate(ys_c):
                yi = int(round(float(yc)))
                y0, y1 = max(0, yi - half), min(h, yi + half + 1)
                for ki, xc in enumerate(xs_c):
                    xi = int(round(float(xc)))
                    x0, x1 = max(0, xi - half), min(w, xi + half + 1)
                    rgb_g[ri, ki] = np.median(arr[y0:y1, x0:x1, :3], axis=(0, 1))
            raw_rgb_grids.append(rgb_g)
        else:
            raw = np.zeros((ys_c.size, xs_c.size), dtype=np.float32)
            for ri, yc in enumerate(ys_c):
                yi = int(round(float(yc)))
                y0, y1 = max(0, yi - half), min(h, yi + half + 1)
                for ki, xc in enumerate(xs_c):
                    xi = int(round(float(xc)))
                    x0, x1 = max(0, xi - half), min(w, xi + half + 1)
                    raw[ri, ki] = float(np.median(arr[y0:y1, x0:x1]))
            raw_gray_grids.append(raw)

    is_diluted = spec.kind in ("mean_srgb", "mean_linear", "jittered_mean", "gaussian_blur")
    if is_rgb:
        all_rgb = np.concatenate([g.reshape(-1, 3) for g in raw_rgb_grids], axis=0)
        bg_rgb, best_ch, fg_est, dark_on_light = estimate_neutral_ink_rgb(all_rgb, linear=(spec.kind == "mean_linear"))
        raw_grids = [g[:, :, best_ch] for g in raw_rgb_grids]
        all_raw = np.concatenate([g.ravel() for g in raw_grids])
        bg_eff = float(bg_rgb[best_ch])
        min_obs, max_obs = float(all_raw.min()), float(all_raw.max())
        if is_diluted:
            fg_eff = float(fg_est) if fg_est is not None else (0.0 if dark_on_light else 255.0)
        else:
            solid_obs = (min_obs <= 55.0) if dark_on_light else (max_obs >= 200.0)
            if solid_obs:
                span = max(1.0, abs(bg_eff - (min_obs if dark_on_light else max_obs)))
                dark = all_raw[all_raw < bg_eff - 0.80 * span] if dark_on_light else all_raw[all_raw > bg_eff + 0.80 * span]
                fg_eff = float(np.median(dark)) if dark.size >= 3 else float(spec.fg)
            else:
                fg_eff = float(fg_est) if fg_est is not None else (0.0 if dark_on_light else 255.0)
    else:
        raw_grids = raw_gray_grids
        all_raw = np.concatenate([g.ravel() for g in raw_grids])
        med_v, min_obs, max_obs = float(np.median(all_raw)), float(all_raw.min()), float(all_raw.max())
        dark_on_light = med_v >= 127.0 or (med_v - min_obs) >= (max_obs - med_v)
        if is_diluted:
            bg_eff = float(np.percentile(all_raw, 90)) if dark_on_light else float(np.percentile(all_raw, 10))
            fg_eff = (
                float(spec.fg)
                if ((dark_on_light and 0 <= spec.fg < min_obs) or ((not dark_on_light) and max_obs < spec.fg <= 255))
                else (0.0 if dark_on_light else 255.0)
            )
        elif spec.bg < 235:
            bg_eff = float(np.percentile(all_raw, 90))
            span = max(1.0, bg_eff - min_obs)
            dark = all_raw[all_raw < bg_eff - 0.80 * span]
            fg_eff = float(np.median(dark)) if (min_obs <= 55.0 and dark.size >= 3) else float(spec.fg)
        else:
            bg_eff = float(spec.bg)
            fg_eff = float(spec.fg)

    denom = float(bg_eff - fg_eff)
    if abs(denom) < 1.0:
        denom = 255.0

    raw0 = raw_grids[0].ravel()
    bright = raw0[raw0 >= bg_eff - 0.15 * abs(denom)] if bg_eff >= fg_eff else raw0[raw0 <= bg_eff + 0.15 * abs(denom)]
    bg_mad = float(np.median(np.abs(bright - float(np.median(bright))))) / abs(denom) if bright.size >= 4 else 0.0
    denoise_bg = bg_mad > 0.008

    fulls: list[np.ndarray] = []
    union_active = np.zeros((ys_c.size, xs_c.size), dtype=bool)
    use_linear = spec.kind == "mean_linear"
    if use_linear:
        bg_lin = float((max(0.0, min(255.0, bg_eff)) / 255.0) ** 2.2)
        fg_lin = float((max(0.0, min(255.0, fg_eff)) / 255.0) ** 2.2)
        denom_lin = bg_lin - fg_lin
        if abs(denom_lin) < 1e-4:
            denom_lin = 1.0
    for raw in raw_grids:
        if use_linear:
            raw_lin = np.power(np.clip(raw, 0.0, 255.0) / 255.0, 2.2)
            full = np.clip((bg_lin - raw_lin) / denom_lin, 0.0, 1.0).astype(np.float32)
        else:
            full = np.clip((bg_eff - raw) / denom, 0.0, 1.0).astype(np.float32)
        if denoise_bg:
            full = np.where(full < 0.04, 0.0, full).astype(np.float32)
        union_active |= full > (0.04 if is_diluted else 0.06)
        fulls.append(full)

    if not np.any(union_active):
        r0, r1, c0, c1 = 0, ys_c.size, 0, xs_c.size
    else:
        ar, ac = np.where(union_active)
        r0 = max(0, int(ar.min()) - 1)
        r1 = min(ys_c.size, int(ar.max()) + 2)
        c0 = max(0, int(ac.min()) - 1)
        c1 = min(xs_c.size, int(ac.max()) + 2)
    return [f[r0:r1, c0:c1] for f in fulls], r0, r1, c0, c1


def extract_active_alpha_grids(
    targets: list[np.ndarray],
    spec: DegradationSpec,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample all frames on the float grid and return (alphas, xs_rel, ys_rel, xs_c_crop, ys_c_crop)."""
    a0 = np.asarray(targets[0], dtype=np.float32)
    h, w = a0.shape[:2]
    if spec.kind == "pixel_scatter":
        bx = by = 4.0
        ox = oy = 0.0
    else:
        bx, by = float(spec.block_x), float(spec.block_y)
        ox, oy = float(spec.offset_x) % bx, float(spec.offset_y) % by
    xs_c = _uniform_centers(w, bx, ox)
    ys_c = _uniform_centers(h, by, oy)
    if xs_c.size == 0 or ys_c.size == 0:
        z = np.zeros(1, dtype=np.int32)
        zf = np.zeros(1, dtype=np.float64)
        return [np.zeros((1, 1), dtype=np.float32) for _ in targets], z, z, zf, zf
    alphas, r0, r1, c0, c1 = _sample_active_alpha_at_centers(targets, spec, xs_c, ys_c)
    xs_crop = xs_c[c0:c1]
    ys_crop = ys_c[r0:r1]
    c_ref = min(1, xs_crop.size - 1)
    r_ref = min(1, ys_crop.size - 1)
    is_mean_grid = spec.kind in ("mean_srgb", "mean_linear", "jittered_mean")
    xs_i = (np.floor(xs_crop + 1e-6) if is_mean_grid else np.round(xs_crop)).astype(np.int32)
    ys_i = (np.floor(ys_crop + 1e-6) if is_mean_grid else np.round(ys_crop)).astype(np.int32)
    xs_rel = xs_i - int(xs_i[c_ref])
    ys_rel = ys_i - int(ys_i[r_ref])
    return alphas, xs_rel, ys_rel, xs_crop, ys_crop


def _alt_boundary(k: np.ndarray | int, b_lo: int, b_hi: int, phase: int) -> np.ndarray | float:
    first = b_lo if phase == 0 else b_hi
    pair_sum = b_lo + b_hi
    if isinstance(k, np.ndarray):
        return (k // 2) * pair_sum + (k % 2) * first
    return (k // 2) * pair_sum + (k % 2) * first


def _align_peaks(peaks: np.ndarray, approx_b: float, approx_off: float) -> tuple[np.ndarray, np.ndarray]:
    """Filter edge centroids (in boundary coords p+1.0) close to a periodic grid and assign indices k."""
    if peaks.size < 3 or approx_b < 2.0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
    edges = peaks + 1.0
    aligned: list[float] = []
    for e in edges:
        dist = (e - approx_off) % approx_b
        dist = min(dist, approx_b - dist)
        if dist <= 0.38 * approx_b:
            aligned.append(float(e))
    if len(aligned) < 3:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
    arr = np.asarray(aligned, dtype=np.float64)
    ks = np.round((arr - arr[0]) / approx_b).astype(np.int64)
    return arr, ks


def _fit_linear_edges(edges: np.ndarray, u: np.ndarray) -> tuple[float, float, float]:
    if edges.size < 2 or float(np.ptp(u)) < 1.0:
        return 1.0, 0.0, 999.0
    s, c = np.polyfit(u.astype(np.float64), edges.astype(np.float64), 1)
    resid = float(np.max(np.abs(edges - (s * u + c))))
    return float(s), float(c), resid


def _build_native_axis(length: int, s: float, c: float, b_lo: int, b_hi: int, phase: int, *, use_floor: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return observed block centers (obs_c) and pre-resize integer native pixel centers (nat_c)."""
    obs_c: list[float] = []
    nat_c: list[int] = []
    k = int(math.floor(-c / max(1e-6, s * 0.5 * (b_lo + b_hi)))) - 2
    while True:
        u0 = float(_alt_boundary(k, b_lo, b_hi, phase))
        u1 = float(_alt_boundary(k + 1, b_lo, b_hi, phase))
        e0 = s * u0 + c
        e1 = s * u1 + c
        ec = 0.5 * (e0 + e1)
        if ec >= length - 1:
            break
        if ec >= 1 and e1 > 0:
            obs_c.append(ec)
            mid_u = 0.5 * (u0 + u1)
            nat_c.append(int(math.floor(mid_u + 1e-6) if use_floor else round(mid_u)))
        k += 1
    return np.asarray(obs_c, dtype=np.float64), np.asarray(nat_c, dtype=np.int32)


def _axis_profile(targets: list[np.ndarray], axis: int) -> np.ndarray:
    a0 = np.asarray(targets[0], dtype=np.float32)
    if a0.ndim == 3 and a0.shape[2] >= 3:
        spans = [float(np.percentile(a0[:, :, ci], 99) - np.percentile(a0[:, :, ci], 1)) for ci in range(3)]
        if max(spans) < 12.0:
            spans = [float(a0[:, :, ci].max() - a0[:, :, ci].min()) for ci in range(3)]
        best_ch = int(np.argmax(spans))
        gray = a0[:, :, best_ch]
    else:
        gray = a0
    if axis == 1:
        return np.abs(np.diff(gray, axis=1)).mean(axis=0)
    return np.abs(np.diff(gray, axis=0)).mean(axis=1)


def _make_grid(
    targets: list[np.ndarray],
    spec: DegradationSpec,
    xs_c: np.ndarray,
    ys_c: np.ndarray,
    xs_nat_all: np.ndarray,
    ys_nat_all: np.ndarray,
    scale_x: float,
    scale_y: float,
    b_lo: int,
    b_hi: int,
    is_alternating: bool,
    edge_resid: float,
    label: str,
) -> NativeGrid:
    alphas, r0, r1, c0, c1 = _sample_active_alpha_at_centers(targets, spec, xs_c, ys_c)
    xs_nat = xs_nat_all[c0:c1].astype(np.int32)
    ys_nat = ys_nat_all[r0:r1].astype(np.int32)
    c_ref = min(1, xs_nat.size - 1)
    r_ref = min(1, ys_nat.size - 1)
    xs_rel = xs_nat - int(xs_nat[c_ref])
    ys_rel = ys_nat - int(ys_nat[r_ref])
    return NativeGrid(
        obs_alphas=alphas,
        xs_rel=xs_rel,
        ys_rel=ys_rel,
        xs_nat=xs_nat,
        ys_nat=ys_nat,
        scale_x=float(scale_x),
        scale_y=float(scale_y),
        b_lo=int(b_lo),
        b_hi=int(b_hi),
        is_alternating=is_alternating,
        edge_resid=float(edge_resid),
        label=label,
    )


def fit_native_grid(targets: list[np.ndarray], spec: DegradationSpec, *, max_candidates: int = 5) -> list[NativeGrid]:
    """Infer ranked uniform and alternating native block grids matching observed edge centroids."""
    a0 = np.asarray(targets[0], dtype=np.float32)
    h, w = a0.shape[:2]
    alphas, xs_rel, ys_rel, xs_crop, ys_crop = extract_active_alpha_grids(targets, spec)
    bx, by = float(spec.block_x), float(spec.block_y)
    ox, oy = float(spec.offset_x) % bx, float(spec.offset_y) % by

    is_mean_grid = spec.kind in ("mean_srgb", "mean_linear", "jittered_mean")
    base_xs_nat = (np.floor(xs_crop + 1e-6) if is_mean_grid else np.round(xs_crop)).astype(np.int32)
    base_ys_nat = (np.floor(ys_crop + 1e-6) if is_mean_grid else np.round(ys_crop)).astype(np.int32)
    bx_round = max(1, int(round(bx)))
    baseline = NativeGrid(
        obs_alphas=alphas,
        xs_rel=xs_rel,
        ys_rel=ys_rel,
        xs_nat=base_xs_nat,
        ys_nat=base_ys_nat,
        scale_x=1.0,
        scale_y=1.0,
        b_lo=bx_round,
        b_hi=bx_round,
        is_alternating=False,
        edge_resid=999.0,
        label=f"obs({bx:.2f}x{by:.2f})",
    )

    if spec.kind == "pixel_scatter" or h < 6 or w < 6:
        return [baseline]

    px = _axis_profile(targets, axis=1)
    py = _axis_profile(targets, axis=0)
    peaks_x = measure_peak_centroids(px)
    peaks_y = measure_peak_centroids(py)
    edges_x, kx = _align_peaks(peaks_x, bx, ox)
    edges_y, ky = _align_peaks(peaks_y, by, oy)

    # Measure observed-space uniform fit residual
    if edges_x.size >= 3 and int(np.ptp(kx)) >= 2:
        sx_obs, cx_obs, rx_obs = _fit_linear_edges(edges_x, kx)
        baseline.edge_resid = rx_obs
    else:
        sx_obs, cx_obs, rx_obs = bx, ox, 999.0
    if edges_y.size >= 2 and int(np.ptp(ky)) >= 1:
        sy_obs, cy_obs, ry_obs = _fit_linear_edges(edges_y, ky)
    else:
        sy_obs, cy_obs, ry_obs = by, oy, 999.0

    # Also test uniform native periods (e.g. rescaled uniform 16/18 mosaic)
    candidates: list[NativeGrid] = []
    seen: set[tuple[int, int, int, int]] = set()

    def _add_candidate(grid: NativeGrid, phase: int) -> None:
        key = (grid.b_lo, grid.b_hi, int(round(grid.scale_x * 1000.0)), phase)
        if key in seen:
            return
        seen.add(key)
        candidates.append(grid)

    if edges_x.size >= 3 and int(np.ptp(kx)) >= 2:
        # 1) Alternating (B_lo, B_hi) pairs with both phases
        alt_hits: list[tuple[float, int, int, int, float, float, float, float, int]] = []
        for b_lo, b_hi in ALTERNATING_PAIRS:
            for phase in (0, 1):
                ux = _alt_boundary(kx, b_lo, b_hi, phase)
                sx, cx, rx = _fit_linear_edges(edges_x, ux)
                if not (0.2 < sx < 4.0 and rx <= 0.65):
                    continue
                # Check y-axis consistency (allow either matching phase 0/1 or shared scale sx)
                best_y = (rx, sx, cy_obs, phase)
                if edges_y.size >= 2 and int(np.ptp(ky)) >= 1:
                    best_ry = 999.0
                    for ph_y in (0, 1):
                        uy = _alt_boundary(ky, b_lo, b_hi, ph_y)
                        sy_fit, cy_fit, ry_fit = _fit_linear_edges(edges_y, uy)
                        if abs(sy_fit - sx) <= 0.08 * sx and ry_fit < best_ry:
                            best_ry = ry_fit
                            best_y = (max(rx, ry_fit), sy_fit, cy_fit, ph_y)
                    if best_ry > 0.75:
                        # Fall back to fixed-scale intercept fit using sx
                        uy0 = _alt_boundary(ky, b_lo, b_hi, phase)
                        cy0 = float(np.median(edges_y - sx * uy0))
                        ry0 = float(np.max(np.abs(edges_y - (sx * uy0 + cy0))))
                        if ry0 <= 0.75:
                            best_y = (max(rx, ry0), sx, cy0, phase)
                else:
                    cy0 = float(oy)
                    best_y = (rx, sx, cy0, phase)
                alt_hits.append((best_y[0], b_lo, b_hi, phase, sx, cx, best_y[1], best_y[2], best_y[3]))

        # Sort alternating hits by max edge residual, then prefer native block sizes closer to typical 16/18 before 8/9
        alt_hits.sort(key=lambda t: (round(t[0], 3), -t[1]))
        for resid, b_lo, b_hi, ph_x, sx, cx, sy, cy, ph_y in alt_hits:
            xs_c, xs_nat = _build_native_axis(w, sx, cx, b_lo, b_hi, ph_x, use_floor=is_mean_grid)
            ys_c, ys_nat = _build_native_axis(h, sy, cy, b_lo, b_hi, ph_y, use_floor=is_mean_grid)
            if xs_c.size == 0 or ys_c.size == 0:
                continue
            label = f"alt({b_lo}/{b_hi}@{sx:.4f}x,p{ph_x})"
            _add_candidate(
                _make_grid(targets, spec, xs_c, ys_c, xs_nat, ys_nat, sx, sy, b_lo, b_hi, True, resid, label),
                ph_x,
            )

        # 2) Uniform pre-resize native block sizes (e.g. B_orig in (16, 18) for 13.5..17.5 or round(bx))
        u_sizes: list[int] = list(UNIFORM_NATIVES)
        if abs(bx - round(bx)) > 0.08 and bx_round not in u_sizes:
            u_sizes.append(bx_round)
        u_hits: list[tuple[float, int, float, float, float, float]] = []
        for b_nat in u_sizes:
            if not (0.55 * b_nat <= bx <= 1.65 * b_nat) and b_nat != bx_round:
                continue
            ux = kx * b_nat
            sx, cx, rx = _fit_linear_edges(edges_x, ux)
            if not (0.2 < sx < 4.0 and rx <= 0.65):
                continue
            if edges_y.size >= 2 and int(np.ptp(ky)) >= 1:
                uy = ky * b_nat
                sy, cy, ry = _fit_linear_edges(edges_y, uy)
                if abs(sy - sx) > 0.08 * sx or ry > 0.75:
                    cy = float(np.median(edges_y - sx * uy))
                    sy = sx
                    ry = float(np.max(np.abs(edges_y - (sx * uy + cy))))
                resid = max(rx, ry)
            else:
                sy, cy, resid = sx, oy, rx
            u_hits.append((resid, b_nat, sx, cx, sy, cy))
        u_hits.sort(key=lambda t: (round(t[0], 3), abs(t[1] - bx)))
        for resid, b_nat, sx, cx, sy, cy in u_hits:
            xs_c, xs_nat = _build_native_axis(w, sx, cx, b_nat, b_nat, 0, use_floor=is_mean_grid)
            ys_c, ys_nat = _build_native_axis(h, sy, cy, b_nat, b_nat, 0, use_floor=is_mean_grid)
            if xs_c.size == 0 or ys_c.size == 0:
                continue
            label = f"uni({b_nat}@{sx:.4f}x)"
            _add_candidate(
                _make_grid(targets, spec, xs_c, ys_c, xs_nat, ys_nat, sx, sy, b_nat, b_nat, False, resid, label),
                0,
            )

    # Order: lowest edge_resid first (preferring alternating/uniform native fits that beat baseline)
    candidates.sort(key=lambda g: (round(g.edge_resid, 3), 0 if g.is_alternating else 1, -g.b_lo))
    out: list[NativeGrid] = []
    # Include best recovered native grids plus baseline if not redundant
    for g in candidates:
        out.append(g)
        if len(out) >= max(1, max_candidates - 1):
            break
    if not out or (baseline.edge_resid <= out[0].edge_resid + 0.05 and len(out) < max_candidates):
        out.append(baseline)
    return out[:max_candidates]


def _estimate_fill_rgb(rgb: np.ndarray, box: RegionBox) -> np.ndarray:
    h, w = rgb.shape[:2]
    x0, y0 = max(0, box.x), max(0, box.y)
    x1, y1 = min(w, box.x + box.w), min(h, box.y + box.h)
    patch = rgb[y0:y1, x0:x1, :3].astype(np.float32)
    if patch.size == 0:
        return np.array([255.0, 255.0, 255.0], dtype=np.float32)
    luma = patch[..., 0] * 0.299 + patch[..., 1] * 0.587 + patch[..., 2] * 0.114
    thr = float(np.percentile(luma, 75))
    bg_px = patch[luma >= thr]
    if bg_px.shape[0] < 4:
        bg_px = patch.reshape(-1, 3)
    return np.median(bg_px, axis=0).astype(np.float32)


def group_bubbles_for_calibration(
    regions: list[tuple[RegionBox, DegradationSpec, dict[str, Any]]],
    rgb: np.ndarray,
    *,
    max_rgb_diff: float = 24.0,
    max_block_diff: float = 0.6,
) -> list[list[int]]:
    """Group region indices sharing fill RGB (max diff <= 24) and block_x (|Δ| <= 0.6)."""
    n = len(regions)
    if n == 0:
        return []
    fills = [_estimate_fill_rgb(rgb, box) for box, _, _ in regions]
    bxs = [float(spec.block_x) for _, spec, _ in regions]

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i in range(n):
        for j in range(i + 1, n):
            if float(np.max(np.abs(fills[i] - fills[j]))) <= max_rgb_diff and abs(bxs[i] - bxs[j]) <= max_block_diff:
                _union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)
    return [sorted(v) for _, v in sorted(groups.items())]
