"""Native pre-resize grid inversion and dominant-channel alpha extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from unmosaic.schema import DegradationSpec, RegionBox

ALTERNATING_PAIRS: tuple[tuple[int, int], ...] = ((16, 17), (15, 16), (17, 18), (18, 19), (8, 9), (9, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15))
UNIFORM_NATIVES: tuple[int, ...] = (16, 18, 14, 12, 10, 8, 9, 15, 17, 20)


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


def measure_peak_centroids(profile: np.ndarray, rel_thresh: float = 0.12) -> np.ndarray:
    if profile.size < 4 or float(profile.max()) * rel_thresh <= 1e-6:
        return np.zeros(0, dtype=np.float64)
    above = np.where(profile > float(profile.max()) * rel_thresh)[0]
    if above.size == 0:
        return np.zeros(0, dtype=np.float64)
    peaks: list[float] = []
    for grp in np.split(above, np.where(np.diff(above) > 1)[0] + 1):
        sl = grp if grp.size <= 3 else np.arange(max(int(grp[0]), int(grp[int(np.argmax(profile[grp]))]) - 1), min(int(grp[-1]) + 1, int(grp[int(np.argmax(profile[grp]))]) + 2), dtype=np.int64)
        w = profile[sl].astype(np.float64)
        peaks.append(float(np.sum(sl * w) / max(1e-6, float(np.sum(w)))))
    return np.asarray(peaks, dtype=np.float64)


def edge_phase(profile: np.ndarray, pitch: int) -> tuple[int, float]:
    """Estimate the boundary phase from repeated edges, including partial first cells."""
    if pitch < 2 or profile.size < pitch + 1:
        return 0, 0.0
    excess = np.maximum(profile - np.median(profile), 0.0)
    # Difference i straddles boundary i+1. Clip an isolated strong border so
    # that at least two different grid lines must support the same phase.
    nonzero = excess[excess > 0.05 * excess.max()]
    if nonzero.size < 2:
        return 0, 0.0
    votes = np.minimum(excess, np.median(nonzero) * 2)
    phase = (np.arange(len(profile)) + 1) % pitch
    mass = np.bincount(phase, weights=votes, minlength=pitch)
    k = int(mass.argmax())
    if np.count_nonzero((phase == k) & (votes > votes.max() * 0.1)) < 2:
        return 0, 0.0
    return k, float(mass[k] / max(1e-8, mass.sum()))


def resolve_grid_phase(targets: list[np.ndarray], spec: DegradationSpec, *,
                       independent_frame: bool = False) -> tuple[DegradationSpec, bool]:
    """Only let a later frame override an integer offset with strong evidence."""
    if spec.kind not in ("mean_srgb", "mean_linear", "point_sample", "stochastic_point"):
        return spec, False
    shifts = {}
    uniform = True
    for axis, pitch, key in ((1, spec.block_x, "offset_x"), (0, spec.block_y, "offset_y")):
        if abs(pitch - round(pitch)) > 1e-6 or pitch < 3 or pitch > targets[0].shape[axis]:
            uniform = False
            continue
        profile = np.mean([_axis_profile([frame], axis) for frame in targets], axis=0)
        offset, support = edge_phase(profile, round(pitch))
        previous = getattr(spec, key) % pitch
        if ((previous == 0 and offset and support >= 0.65) or
                (independent_frame and float(previous).is_integer() and support >= 0.98 and offset != previous)):
            shifts[key] = float(offset)
        uniform &= support >= 0.98 and offset == shifts.get(key, previous)
    return (replace(spec, **shifts) if shifts else spec), uniform


def _uniform_centers(length: int, b: float, off: float) -> np.ndarray:
    """Block centers for period b and phase off (Invariant I7: uniform integer step under floor)."""
    cs, k = [], -1
    while True:
        x0 = off + k * b
        xc = x0 + 0.5 * b
        if xc >= length - 1:
            break
        if xc >= 0 and x0 + b > 0:
            cs.append(xc)
        k += 1
    return np.asarray(cs, dtype=np.float64)


def estimate_neutral_ink_rgb(rgb_samples: np.ndarray, *, dark_on_light: bool | None = None, linear: bool = False) -> tuple[np.ndarray, int, float | None, bool]:
    """Closed-form neutral-ink solve from tinted-bubble RGB slope: f = (bg_lo - r*bg_hi) / (1 - r)."""
    pts = np.asarray(rgb_samples, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] == 0:
        return np.array([255.0, 255.0, 255.0], dtype=np.float32), 1, None, True
    spans = np.array([float(np.percentile(pts[:, c], 99) - np.percentile(pts[:, c], 1)) for c in range(3)])
    if float(spans.max()) < 12.0:
        spans = np.array([float(pts[:, c].max() - pts[:, c].min()) for c in range(3)])
    best_ch = int(np.argmax(spans))
    ch_v = pts[:, best_ch]
    med_v, min_v, max_v = float(np.median(ch_v)), float(ch_v.min()), float(ch_v.max())
    if dark_on_light is None:
        dark_on_light = med_v >= 127.0 or (med_v - min_v) >= (max_v - med_v)
    bg_mask = ch_v >= float(np.percentile(ch_v, 80)) if dark_on_light else ch_v <= float(np.percentile(ch_v, 20))
    bg_rgb = np.median(pts[bg_mask] if np.any(bg_mask) else pts, axis=0).astype(np.float32)
    c_lo = max((c for c in range(3) if c != best_ch), key=lambda c: abs(float(bg_rgb[c] - bg_rgb[best_ch])))
    pts_w = np.power(np.clip(pts, 0.0, 255.0) / 255.0, 2.2) * 255.0 if linear else pts
    bg_w = np.power(np.clip(bg_rgb, 0.0, 255.0) / 255.0, 2.2) * 255.0 if linear else bg_rgb
    min_w, max_w, fg_est = float(pts_w[:, best_ch].min()), float(pts_w[:, best_ch].max()), None
    if abs(float(bg_w[best_ch] - bg_w[c_lo])) >= 18.0:
        d_hi = (bg_w[best_ch] - pts_w[:, best_ch]) if dark_on_light else (pts_w[:, best_ch] - bg_w[best_ch])
        d_lo = (bg_w[c_lo] - pts_w[:, c_lo]) if dark_on_light else (pts_w[:, c_lo] - bg_w[c_lo])
        dh_max = float(np.max(d_hi))
        ink_m = d_hi >= max(12.0, 0.25 * dh_max)
        if dh_max >= 12.0 and int(np.count_nonzero(ink_m)) >= 3:
            dh, dl = d_hi[ink_m].astype(np.float64), d_lo[ink_m].astype(np.float64)
            den = float(np.sum(dh * dh))
            r = float(np.sum(dh * dl) / den) if den > 1e-6 else 1.0
            if den > 1e-6 and abs(1.0 - r) >= 0.08:
                f_raw = (float(bg_w[c_lo]) - r * float(bg_w[best_ch])) / (1.0 - r)
                f_w = (float(np.clip(f_raw, 0.0, min_w)) if (dark_on_light and -15.0 <= f_raw <= min_w + 15.0)
                       else (float(np.clip(f_raw, max_w, 255.0)) if ((not dark_on_light) and max_w - 15.0 <= f_raw <= 270.0) else None))
                if f_w is not None:
                    fg_est = float(((f_w / 255.0) ** (1.0 / 2.2)) * 255.0) if linear else f_w
    return bg_rgb, best_ch, fg_est, bool(dark_on_light)


def _sample_indices(centers: np.ndarray, step: float, fraction: float, kind: str,
                    *, clipped_length: int | None = None) -> np.ndarray:
    """Map grid centers to source pixels in both absolute and relative coordinates."""
    if kind in ("mean_srgb", "mean_linear", "jittered_mean"):
        return np.floor(centers + 1e-6).astype(np.int32)
    if kind in ("point_sample", "stochastic_point"):
        if abs(step - round(step)) < 1e-6:
            # Rounding successive half-integers would alternate b-1/b+1 strides.
            left = np.floor(centers - step / 2 + 1e-6)
            if clipped_length is not None:
                right = np.minimum(left + round(step), clipped_length)
                start = np.maximum(0, left)
                # Keep the virtual blank halo outside the source canvas.
                return np.where(centers < 0, left + math.floor(round(step) * fraction),
                                start + np.floor((right - start) * fraction)).astype(np.int32)
            return (left + math.floor(round(step) * fraction)).astype(np.int32)
        # A floating pitch can come from a rescaled screenshot. Keep its
        # continuous phase until the final nearest-pixel lookup.
        centers = centers + (fraction - 0.5) * step
    return np.rint(centers).astype(np.int32)


def _sample_active_alpha_at_centers(arrs: list[np.ndarray], spec: DegradationSpec, xs_c: np.ndarray, ys_c: np.ndarray, *, keep_blank: bool = False) -> tuple[list[np.ndarray], int, int, int, int]:
    a0 = np.asarray(arrs[0], dtype=np.float32)
    h, w = a0.shape[:2]
    is_rgb = a0.ndim == 3 and a0.shape[2] >= 3
    if xs_c.size == 0 or ys_c.size == 0:
        return [np.zeros((1, 1), dtype=np.float32) for _ in arrs], 0, 1, 0, 1
    step = min(float(spec.block_x), float(spec.block_y))
    half = 0 if spec.kind == "pixel_scatter" or step < 3 else (1 if step < 9 else 2)

    def patch_centers(axis: np.ndarray, pitch: float) -> np.ndarray:
        # Keep a 3x3 median window inside an odd-sized block. For rescaled
        # point samples, read the nearest observed pixel at the fitted center.
        if spec.kind in ("point_sample", "stochastic_point") and abs(pitch - round(pitch)) >= 1e-6:
            return np.rint(axis).astype(np.int32)
        return np.floor(axis + 1e-6).astype(np.int32)

    sample_x = patch_centers(xs_c, spec.block_x)
    sample_y = patch_centers(ys_c, spec.block_y)
    sampled = []
    for raw_a in arrs:
        arr = np.asarray(raw_a, dtype=np.float32)
        if is_rgb:
            arr = arr[..., :3]
        delta = np.arange(-half, half + 1)
        yy = sample_y[:, None] + delta
        xx = sample_x[:, None] + delta
        # Median over the true clipped patches, without repeating edge pixels.
        inside = (yy.min() >= 0 and yy.max() < h and xx.min() >= 0 and xx.max() < w)
        if not inside:
            arr = np.pad(arr, [(half, half), (half, half)] + ([(0, 0)] if is_rgb else []), constant_values=np.nan)
            yy, xx = yy + half, xx + half
        patches = arr[yy[:, None, :, None], xx[None, :, None, :]]
        out = (np.median if inside else np.nanmedian)(patches, axis=(2, 3))
        sampled.append(out)
    is_dil = spec.kind in ("mean_srgb", "mean_linear", "jittered_mean", "gaussian_blur")
    # On short grids almost every cell may contain ink. A few identical
    # white/black cells establish the endpoint better than a percentile.
    hard_bg = (not is_rgb and is_dil and ys_c.size <= 4 and spec.bg in (0, 255)
               and np.count_nonzero(sampled[0] == spec.bg) >= 2 and spec.noise_std < 1.)
    if is_rgb:
        bg_rgb, best_ch, fg_est, dark = estimate_neutral_ink_rgb(np.concatenate([g.reshape(-1, 3) for g in sampled], axis=0), linear=(spec.kind == "mean_linear"))
        raw_grids = [g[:, :, best_ch] for g in sampled]
        all_raw = np.concatenate([g.ravel() for g in raw_grids])
        bg_eff = float(bg_rgb[best_ch])
        min_o, max_o = float(all_raw.min()), float(all_raw.max())
        solid = (not is_dil) and ((min_o <= 55.0) if dark else (max_o >= 200.0))
        if solid:
            span = max(1.0, abs(bg_eff - (min_o if dark else max_o)))
            dk = all_raw[all_raw < bg_eff - 0.80 * span] if dark else all_raw[all_raw > bg_eff + 0.80 * span]
            fg_eff = float(np.median(dk)) if dk.size >= 3 else float(spec.fg)
        else:
            fg_eff = float(fg_est) if fg_est is not None else (0.0 if dark else 255.0)
    else:
        raw_grids = sampled
        all_raw = np.concatenate([g.ravel() for g in raw_grids])
        med_v, min_o, max_o = float(np.median(all_raw)), float(all_raw.min()), float(all_raw.max())
        dark = med_v >= 127.0 or (med_v - min_o) >= (max_o - med_v)
        if is_dil:
            bg_eff = float(spec.bg) if hard_bg else float(np.percentile(all_raw, 90 if dark else 10))
            fg_eff = float(spec.fg) if ((dark and 0 <= spec.fg < min_o) or ((not dark) and max_o < spec.fg <= 255)) else (0.0 if dark else 255.0)
        elif spec.bg < 235:
            bg_eff = float(np.percentile(all_raw, 90))
            dk = all_raw[all_raw < bg_eff - 0.80 * max(1.0, bg_eff - min_o)]
            fg_eff = float(np.median(dk)) if (min_o <= 55.0 and dk.size >= 3) else float(spec.fg)
        else:
            bg_eff, fg_eff = float(spec.bg), float(spec.fg)
    denom = float(bg_eff - fg_eff) if abs(bg_eff - fg_eff) >= 1.0 else 255.0
    r0_flat = raw_grids[0].ravel()
    bright = r0_flat[r0_flat >= bg_eff - 0.15 * abs(denom)] if bg_eff >= fg_eff else r0_flat[r0_flat <= bg_eff + 0.15 * abs(denom)]
    denoise = (float(np.median(np.abs(bright - float(np.median(bright))))) / abs(denom) > 0.008) if bright.size >= 4 else False
    use_lin = spec.kind == "mean_linear"
    bg_lin = float((max(0.0, min(255.0, bg_eff)) / 255.0) ** 2.2)
    denom_lin = bg_lin - float((max(0.0, min(255.0, fg_eff)) / 255.0) ** 2.2)
    denom_lin = denom_lin if abs(denom_lin) >= 1e-4 else 1.0
    fulls, union_act = [], np.zeros((ys_c.size, xs_c.size), dtype=bool)
    for raw in raw_grids:
        full = np.clip((bg_lin - np.power(np.clip(raw, 0.0, 255.0) / 255.0, 2.2)) / denom_lin, 0.0, 1.0).astype(np.float32) if use_lin else np.clip((bg_eff - raw) / denom, 0.0, 1.0).astype(np.float32)
        if denoise and not hard_bg:
            full = np.where(full < 0.04, 0.0, full).astype(np.float32)
        union_act |= full > (0.04 if is_dil else 0.06)
        fulls.append(full)
    if not keep_blank and np.any(union_act):
        ar, ac = np.where(union_act)
        r0, r1, c0, c1 = max(0, int(ar.min()) - 1), min(ys_c.size, int(ar.max()) + 2), max(0, int(ac.min()) - 1), min(xs_c.size, int(ac.max()) + 2)
    else:
        r0, r1, c0, c1 = 0, ys_c.size, 0, xs_c.size
    return [f[r0:r1, c0:c1] for f in fulls], r0, r1, c0, c1


def extract_active_alpha_grids(targets: list[np.ndarray], spec: DegradationSpec, *, keep_blank: bool = False) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h, w = np.asarray(targets[0], dtype=np.float32).shape[:2]
    bx, by, ox, oy = (4.0, 4.0, 0.0, 0.0) if spec.kind == "pixel_scatter" else (float(spec.block_x), float(spec.block_y), float(spec.offset_x) % float(spec.block_x), float(spec.offset_y) % float(spec.block_y))
    xs_c, ys_c = _uniform_centers(w, bx, ox), _uniform_centers(h, by, oy)
    if xs_c.size == 0 or ys_c.size == 0:
        z, zf = np.zeros(1, dtype=np.int32), np.zeros(1, dtype=np.float64)
        return [np.zeros((1, 1), dtype=np.float32) for _ in targets], z, z, zf, zf
    alphas, r0, r1, c0, c1 = _sample_active_alpha_at_centers(targets, spec, xs_c, ys_c, keep_blank=keep_blank)
    xs_crop, ys_crop = xs_c[c0:c1], ys_c[r0:r1]
    thr = 0.04 if spec.kind in ("mean_srgb", "mean_linear", "jittered_mean", "gaussian_blur") else 0.06
    if any(float(a[:, 0].max()) > thr for a in alphas if a.size):
        alphas, xs_crop = [np.pad(a, ((0, 0), (1, 0)), mode="constant") for a in alphas], np.concatenate([[xs_crop[0] - bx], xs_crop])
    if any(float(a[0, :].max()) > thr for a in alphas if a.size):
        alphas, ys_crop = [np.pad(a, ((1, 0), (0, 0)), mode="constant") for a in alphas], np.concatenate([[ys_crop[0] - by], ys_crop])
    xs_i = _sample_indices(xs_crop, bx, spec.sample_dx, spec.kind, clipped_length=w if keep_blank else None)
    ys_i = _sample_indices(ys_crop, by, spec.sample_dy, spec.kind, clipped_length=h if keep_blank else None)
    return alphas, xs_i - int(xs_i[min(1, xs_crop.size - 1)]), ys_i - int(ys_i[min(1, ys_crop.size - 1)]), xs_crop, ys_crop


def _alt_boundary(k: np.ndarray | int, b_lo: int, b_hi: int, phase: int) -> np.ndarray | int:
    return (k // 2) * (b_lo + b_hi) + (k % 2) * (b_lo if phase == 0 else b_hi)


def _align_peaks(peaks: np.ndarray, b: float, off: float) -> tuple[np.ndarray, np.ndarray]:
    if peaks.size < 3 or b < 2.0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
    al = [float(p + 1.0) for p in peaks if min((p + 1.0 - off) % b, b - (p + 1.0 - off) % b) <= 0.38 * b]
    if len(al) < 3:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
    arr = np.asarray(al, dtype=np.float64)
    return arr, np.round((arr - arr[0]) / b).astype(np.int64)


def _fit_lin(edges: np.ndarray, u: np.ndarray) -> tuple[float, float, float]:
    if edges.size < 2 or float(np.ptp(u)) < 1.0:
        return 1.0, 0.0, 999.0
    s, c = np.polyfit(u.astype(np.float64), edges.astype(np.float64), 1)
    return float(s), float(c), float(np.max(np.abs(edges - (s * u + c))))


def _build_native_axis(length: int, s: float, c: float, b_lo: int, b_hi: int, phase: int, *, use_floor: bool = False) -> tuple[np.ndarray, np.ndarray]:
    obs_c, nat_c, k = [], [], int(math.floor(-c / max(1e-6, s * 0.5 * (b_lo + b_hi)))) - 2
    while True:
        u0, u1 = float(_alt_boundary(k, b_lo, b_hi, phase)), float(_alt_boundary(k + 1, b_lo, b_hi, phase))
        ec, e1 = 0.5 * (s * (u0 + u1) + 2.0 * c), s * u1 + c
        if ec >= length - 1:
            break
        if ec >= 1 and e1 > 0:
            obs_c.append(ec)
            nat_c.append(int(math.floor(0.5 * (u0 + u1) + 1e-6) if use_floor else round(0.5 * (u0 + u1))))
        k += 1
    return np.asarray(obs_c, dtype=np.float64), np.asarray(nat_c, dtype=np.int32)


def _axis_profile(targets: list[np.ndarray], axis: int) -> np.ndarray:
    a0 = np.asarray(targets[0], dtype=np.float32)
    if a0.ndim == 3 and a0.shape[2] >= 3:
        sp = [float(np.percentile(a0[:, :, ci], 99) - np.percentile(a0[:, :, ci], 1)) for ci in range(3)]
        if max(sp) < 12.0:
            sp = [float(a0[:, :, ci].max() - a0[:, :, ci].min()) for ci in range(3)]
        gray = a0[:, :, int(np.argmax(sp))]
    else:
        gray = a0
    return np.abs(np.diff(gray, axis=axis)).mean(axis=0 if axis == 1 else 1)


def _make_grid(targets: list[np.ndarray], spec: DegradationSpec, xs_c: np.ndarray, ys_c: np.ndarray, xs_na: np.ndarray, ys_na: np.ndarray, sx: float, sy: float, b_lo: int, b_hi: int, is_alt: bool, resid: float, label: str) -> NativeGrid:
    alphas, r0, r1, c0, c1 = _sample_active_alpha_at_centers(targets, spec, xs_c, ys_c)
    xn, yn = xs_na[c0:c1].astype(np.int32), ys_na[r0:r1].astype(np.int32)
    return NativeGrid(alphas, xn - int(xn[min(1, xn.size - 1)]), yn - int(yn[min(1, yn.size - 1)]), xn, yn, float(sx), float(sy), int(b_lo), int(b_hi), is_alt, float(resid), label)


def fit_native_grid(targets: list[np.ndarray], spec: DegradationSpec, *, max_candidates: int = 5) -> list[NativeGrid]:
    h, w = np.asarray(targets[0], dtype=np.float32).shape[:2]
    alphas, xr, yr, xc, yc = extract_active_alpha_grids(targets, spec)
    bx, by, ox, oy = float(spec.block_x), float(spec.block_y), float(spec.offset_x) % float(spec.block_x), float(spec.offset_y) % float(spec.block_y)
    is_m = spec.kind in ("mean_srgb", "mean_linear", "jittered_mean")
    b_round = max(1, int(round(bx)))
    baseline = NativeGrid(alphas, xr, yr, _sample_indices(xc, bx, spec.sample_dx, spec.kind),
                          _sample_indices(yc, by, spec.sample_dy, spec.kind),
                          1.0, 1.0, b_round, b_round, False, 999.0, f"obs({bx:.2f}x{by:.2f})")
    if spec.kind == "pixel_scatter" or h < 6 or w < 6:
        return [baseline]
    ex, kx = _align_peaks(measure_peak_centroids(_axis_profile(targets, 1)), bx, ox)
    ey, ky = _align_peaks(measure_peak_centroids(_axis_profile(targets, 0)), by, oy)
    if ex.size >= 3 and int(np.ptp(kx)) >= 2:
        _, _, baseline.edge_resid = _fit_lin(ex, kx)
    _, cy_obs, _ = _fit_lin(ey, ky) if (ey.size >= 2 and int(np.ptp(ky)) >= 1) else (by, oy, 999.0)
    cands: list[NativeGrid] = []
    seen: set[tuple[int, int, int, int]] = set()
    def _add(g: NativeGrid, ph: int) -> None:
        k = (g.b_lo, g.b_hi, int(round(g.scale_x * 1000.0)), ph)
        if k not in seen:
            seen.add(k); cands.append(g)
    if ex.size >= 3 and int(np.ptp(kx)) >= 2:
        alt_hits = []
        for b_lo, b_hi in ALTERNATING_PAIRS:
            for ph in (0, 1):
                sx, cx, rx = _fit_lin(ex, _alt_boundary(kx, b_lo, b_hi, ph))
                if not (0.2 < sx < 4.0 and rx <= 0.65):
                    continue
                best_y = (rx, sx, oy if ey.size < 2 else cy_obs, ph)
                if ey.size >= 2 and int(np.ptp(ky)) >= 1:
                    best_ry = 999.0
                    for phy in (0, 1):
                        sy_f, cy_f, ry_f = _fit_lin(ey, _alt_boundary(ky, b_lo, b_hi, phy))
                        if abs(sy_f - sx) <= 0.08 * sx and ry_f < best_ry:
                            best_ry, best_y = ry_f, (max(rx, ry_f), sy_f, cy_f, phy)
                    if best_ry > 0.75:
                        uy0 = _alt_boundary(ky, b_lo, b_hi, ph)
                        cy0 = float(np.median(ey - sx * uy0))
                        ry0 = float(np.max(np.abs(ey - (sx * uy0 + cy0))))
                        if ry0 <= 0.75:
                            best_y = (max(rx, ry0), sx, cy0, ph)
                alt_hits.append((best_y[0], b_lo, b_hi, ph, sx, cx, best_y[1], best_y[2], best_y[3]))
        for res, b_lo, b_hi, phx, sx, cx, sy, cy, phy in sorted(alt_hits, key=lambda t: (round(t[0], 3), -t[1])):
            xsc, xsn = _build_native_axis(w, sx, cx, b_lo, b_hi, phx, use_floor=is_m)
            ysc, ysn = _build_native_axis(h, sy, cy, b_lo, b_hi, phy, use_floor=is_m)
            if xsc.size and ysc.size:
                _add(_make_grid(targets, spec, xsc, ysc, xsn, ysn, sx, sy, b_lo, b_hi, True, res, f"alt({b_lo}/{b_hi}@{sx:.4f}x,p{phx})"), phx)
        u_sizes = list(UNIFORM_NATIVES) + ([b_round] if abs(bx - round(bx)) > 0.08 and b_round not in UNIFORM_NATIVES else [])
        u_hits = []
        for bn in u_sizes:
            if not (0.55 * bn <= bx <= 1.65 * bn) and bn != b_round:
                continue
            sx, cx, rx = _fit_lin(ex, kx * bn)
            if not (0.2 < sx < 4.0 and rx <= 0.65):
                continue
            if ey.size >= 2 and int(np.ptp(ky)) >= 1:
                sy, cy, ry = _fit_lin(ey, ky * bn)
                if abs(sy - sx) > 0.08 * sx or ry > 0.75:
                    cy, sy, ry = float(np.median(ey - sx * ky * bn)), sx, float(np.max(np.abs(ey - (sx * ky * bn + float(np.median(ey - sx * ky * bn))))))
                res = max(rx, ry)
            else:
                sy, cy, res = sx, oy, rx
            u_hits.append((res, bn, sx, cx, sy, cy))
        for res, bn, sx, cx, sy, cy in sorted(u_hits, key=lambda t: (round(t[0], 3), abs(t[1] - bx))):
            xsc, xsn = _build_native_axis(w, sx, cx, bn, bn, 0, use_floor=is_m)
            ysc, ysn = _build_native_axis(h, sy, cy, bn, bn, 0, use_floor=is_m)
            if xsc.size and ysc.size:
                _add(_make_grid(targets, spec, xsc, ysc, xsn, ysn, sx, sy, bn, bn, False, res, f"uni({bn}@{sx:.4f}x)"), 0)
    cands.sort(key=lambda g: (round(g.edge_resid, 3), 0 if g.is_alternating else 1, -g.b_lo))
    out = cands[: max(1, max_candidates - 1)]
    if not out or (baseline.edge_resid <= out[0].edge_resid + 0.05 and len(out) < max_candidates):
        out.append(baseline)
    return out[:max_candidates]


def group_bubbles_for_calibration(regions: list[tuple[RegionBox, DegradationSpec, dict[str, Any]]], rgb: np.ndarray, *, max_rgb_diff: float = 24.0, max_block_diff: float = 0.6) -> list[list[int]]:
    n = len(regions)
    if n == 0:
        return []
    h, w = rgb.shape[:2]
    fills = []
    for box, _, _ in regions:
        p = rgb[max(0, box.y) : min(h, box.y + box.h), max(0, box.x) : min(w, box.x + box.w), :3].astype(np.float32)
        if p.size == 0:
            fills.append(np.array([255.0, 255.0, 255.0], dtype=np.float32)); continue
        luma = p[..., 0] * 0.299 + p[..., 1] * 0.587 + p[..., 2] * 0.114
        bg = p[luma >= float(np.percentile(luma, 75))]
        fills.append(np.median(bg if bg.shape[0] >= 4 else p.reshape(-1, 3), axis=0).astype(np.float32))
    parent = list(range(n))
    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i in range(n):
        for j in range(i + 1, n):
            if float(np.max(np.abs(fills[i] - fills[j]))) <= max_rgb_diff and abs(float(regions[i][1].block_x) - float(regions[j][1].block_x)) <= max_block_diff:
                ra, rb = _find(i), _find(j)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)
    return [sorted(v) for _, v in sorted(groups.items())]
