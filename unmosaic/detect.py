"""Stage 1: Per-region degradation probe and in-process bubble/line discovery."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from unmosaic.color import ink_axis

from unmosaic.grid import edge_phase, measure_peak_centroids
from unmosaic.kernel import block_boxes, to_luma
from unmosaic.schema import DegradationSpec, RegionBox


def _estimate_block_axis(profile: np.ndarray, min_b: int = 3, max_b: int = 40) -> tuple[float, float, float]:
    n = profile.size
    if n < min_b * 2:
        return 8.0, 0.0, 0.0
    max_b = min(max_b, n // 2)
    g_mean, total = float(np.mean(profile)) + 1e-6, float(np.sum(profile)) + 1e-6
    best_b, best_off, best_sc = 8, 0, 0.0
    boundaries = np.arange(1, n + 1)
    full_pitch = None
    strongest = float(profile.max())
    for b in range(min_b, max_b + 1):
        phase = boundaries % b
        mass = np.bincount(phase, weights=profile, minlength=b)
        count = np.bincount(phase, minlength=b)
        scores = np.where(count >= 2, mass ** 2 / (total * g_mean * count), 0.0)
        off = int(scores.argmax())
        # A harmonic may align only the two darkest strokes. Prefer the
        # largest pitch explaining essentially every visible grid boundary.
        if mass[off] >= 0.98 * total and mass[off] > 1.05 * strongest:
            full_pitch = b, off, float(scores[off])
        if scores[off] > best_sc + 1e-6:
            best_b, best_off, best_sc = b, off, float(scores[off])
    if full_pitch is not None:
        best_b, best_off, best_sc = full_pitch
    offset, support = edge_phase(profile, best_b)
    if support >= 0.65:
        best_off = offset
    return float(best_b), float(best_off), float(best_sc)


def _refine_float_period(profile: np.ndarray, approx_b: float, approx_off: float) -> tuple[float, float]:
    if profile.size < 8 or approx_b < 3.0 or float(profile.max()) * 0.12 <= 1e-6:
        return approx_b, approx_off
    peaks = measure_peak_centroids(profile)
    aligned = [p for p in peaks if min(((p + 1.0) - approx_off) % approx_b, approx_b - ((p + 1.0) - approx_off) % approx_b) <= 0.35 * approx_b]
    if len(aligned) < 4:
        return approx_b, approx_off
    arr_p = np.array(aligned, dtype=np.float64)
    ks = np.round((arr_p - arr_p[0]) / approx_b)
    if float(ks.max() - ks.min()) < 4.0:
        return approx_b, approx_off
    b_fit, p0_fit = np.polyfit(ks, arr_p, 1)
    if float(np.max(np.abs(arr_p - (b_fit * ks + p0_fit)))) < 0.65 and abs(b_fit - approx_b) < 0.85 and b_fit >= 3.0:
        phase = (p0_fit + 1.0) % b_fit
        return float(b_fit), 0.0 if abs(phase - b_fit) < 1e-6 else float(phase)
    return approx_b, approx_off


def _block_flatness(arr: np.ndarray, bx: float, by: float, ox: float, oy: float, tol: float = 3.0) -> tuple[float, float, np.ndarray]:
    h, w = arr.shape
    spec = DegradationSpec(kind="mean_srgb", block_x=float(bx), block_y=float(by), offset_x=float(ox) % float(bx), offset_y=float(oy) % float(by))
    flat = total = 0
    stds, means = [], []
    for y0, y1, x0, x1 in block_boxes(h, w, spec):
        patch = arr[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        core = patch[1:-1, 1:-1] if (patch.shape[0] >= 4 and patch.shape[1] >= 4) else patch
        m = float(core.mean())
        means.append(m); stds.append(float(core.std()))
        flat += int(np.count_nonzero(np.abs(core - m) <= tol)); total += core.size
    m_arr = np.array(means, dtype=np.float32)
    bg_std = float(np.median([stds[int(i)] for i in np.argsort(np.abs(m_arr - float(np.median(m_arr))))[: max(1, len(stds) // 2)]])) if stds else 0.0
    return float(flat) / max(1, total), bg_std, m_arr


def _double_box_radius(power: np.ndarray, width: int, floor: float, sigma: float) -> int:
    """Look for a sliding mean's first spectral zero followed by a side lobe.

    Two passes leave a measurable secondary lobe. After many passes the
    lobe is usually lost in noise, so keep the effective Gaussian estimate.
    """
    fx = np.fft.rfftfreq(width)
    fy = np.abs(np.fft.fftfreq(len(power)))
    for radius in range(1, 7):
        pitch = 2 * radius + 1
        # A spectral zero locates the window. Estimate the pass count
        # independently from its variance and the roll-off around the zero.
        passes = sigma ** 2 / (radius * (radius + 1) / 3)
        if width < 10 * pitch or not 0.70 < math.sqrt(passes / 2) < 1.35:
            continue
        profile = power[fy * pitch < 0.54].mean(axis=0)
        def band(lo, hi):
            values = profile[(fx * pitch >= lo) & (fx * pitch < hi)]
            return float(values.mean()) if values.size else 0.0
        low, valley, side = band(0.66, 0.80), band(0.94, 1.06), band(1.28, 1.58)
        if (low > max(25., 20 * floor) and valley < max(1., 3 * floor)
                and side > max(2.5, 6 * floor, 5 * valley)):
            if 1.5 <= passes <= 2.5:
                return radius
            # Glyphs bias the variance estimate. Regress log power against
            # the box response, allowing a power-law envelope for the ink.
            # Omit the noise floor and the singularity at the first zero.
            f = fx * pitch
            valid = ((f > 0.35) & (f < 1.65) & (np.abs(f - 1) > 0.035)
                     & (profile > max(1., 3 * floor)))
            x = f[valid]
            if np.count_nonzero(x < 1) < 3 or np.count_nonzero(x > 1) < 2:
                continue
            response = np.log((np.sinc(x) / np.sinc(x / pitch)) ** 2)
            design = np.column_stack((np.ones_like(x), np.log(x), response))
            order = np.linalg.lstsq(design, np.log(profile[valid] - floor), rcond=None)[0][-1]
            if 1.5 <= order <= 2.5:
                return radius
    return 0


def _blur_profile(arr: np.ndarray, fallback: float) -> tuple[float, int, int]:
    """Estimate the effective Gaussian width from radial power after removing white noise."""
    h, w = arr.shape
    if min(h, w) < 12 or max(h, w) < 32:
        return fallback, 0, 0
    # Limit FFT memory on full-screen probes. Use the patch with the most ink.
    if h > 512 or w > 1024:
        y, x = np.unravel_index(np.argmax(np.abs(arr - np.median(arr))), arr.shape)
        y, x = max(0, min(h - 512, y - 256)), max(0, min(w - 1024, x - 512))
        arr = arr[y:y + 512, x:x + 1024]
        h, w = arr.shape
    power = np.abs(np.fft.rfft2(arr - np.median(arr))) ** 2 / arr.size
    q = (np.fft.rfftfreq(w) ** 2 + np.fft.fftfreq(h)[:, None] ** 2) * (2 * np.pi) ** 2
    floor = float(np.median(power[q > 8])) / math.log(2)
    # Estimate scatter before searching for a Gaussian slope. Strong glass
    # can wipe out all but one of the ordinary radial bands. White noise
    # contributes the same variance at each nonzero spatial lag.
    def structure(step: int) -> float:
        return float(np.mean((arr[:, step:] - arr[:, :-step]) ** 2)
                     + np.mean((arr[step:] - arr[:-step]) ** 2))
    d1, d3 = structure(1), structure(3)
    ratio = d1 / max(1e-5, d3)
    border = np.concatenate((arr[0], arr[-1]))
    noise = float(np.median(np.abs(border - np.median(border)))) * 1.4826
    scattered = ratio > 0.29 and floor > max(6., 3 * noise ** 2)
    if (scattered and ratio >= .68) or (1. < floor < 8. and .13 < ratio < .26):
        # For a locally smooth line, (D3-D1)/8 estimates the gradient
        # energy. Relate it to the noise power to resolve larger offsets.
        spread = math.sqrt(max(0., floor - noise ** 2) * 8 / max(1., d3 - d1))
        radius = int(np.clip(round(1.3 * spread), 3, 6))
        fine = np.minimum((q / .025).astype(np.int32), 13).ravel()
        energy = np.bincount(fine, weights=power.ravel(), minlength=14) / np.maximum(
            1, np.bincount(fine, minlength=14))
        strong = np.flatnonzero(energy[1:13] > 2 * floor) + 1
        if strong.size >= 3:
            slope = np.polyfit(strong * .025, np.log(energy[strong] - floor), 1)[0]
            if not scattered and slope < -14.:
                # Displacement followed by smoothing leaves a correlated
                # residual. Use the envelope below the noise-dominated tail.
                return round(min(9., .88 * math.sqrt(-slope)), 2), 0, 0
            if scattered and slope < -10.:
                effective = .75 * math.sqrt(-slope)
                return round(float(np.clip(effective, 2., 9.)), 2), radius, 0
    # In frequency space, log power falls as -sigma^2 * angular_frequency^2.
    step = 0.1 if fallback >= 2.0 else 0.2
    bands = np.minimum((q / step).astype(np.int32), 12).ravel()
    energy = np.bincount(bands, weights=power.ravel(), minlength=13) / np.maximum(1, np.bincount(bands, minlength=13))
    # Under strong blur the signal can end within the first two bands.
    # Quantization then creates small high-frequency peaks which flatten
    # the estimated slope. Resolve the low frequencies more finely and
    # stop at the first sustained noise floor.
    if floor < 6. and energy[1] > 100 * floor and energy[3] < max(4., 8. * floor):
        fine = np.minimum((q / 0.05).astype(np.int32), 13).ravel()
        spectrum = np.bincount(fine, weights=power.ravel(), minlength=14) / np.maximum(
            1, np.bincount(fine, minlength=14))
        strong = np.flatnonzero(spectrum[1:13] > max(2., 10 * floor)) + 1
        if len(strong) >= 3:
            strong = strong[:9]
            slope = np.polyfit(strong * 0.05, np.log(spectrum[strong] - floor), 1)[0]
            # At low frequencies the glyph envelope contributes additional
            # attenuation. Use the estimate only on a clearly steep roll-off.
            if slope < -22.:
                return round(min(9., 0.80 * math.sqrt(-slope)), 2), 0, 0
    selected = np.flatnonzero(energy[1:12] > max(1e-4, 3 * floor))[:5] + 1
    if selected.size < 2:
        selected = np.flatnonzero(energy[1:12] > floor + 1e-5)[:3] + 1
    if selected.size < 2:
        return fallback, 0, 0
    slope = np.polyfit(selected * step, np.log(energy[selected] - floor), 1)[0]
    # Compensate for the intrinsic bandwidth of the unblurred strokes.
    sigma = round(float(np.clip(math.sqrt(max(0., -slope)) * 0.90, 0.7, 7.0)), 2)
    radius = 0
    if scattered:
        radius = 1 if ratio < 0.49 else (2 if ratio < 0.70 else 3)
    box = 0 if radius else _double_box_radius(power, w, floor, sigma)
    return sigma, radius, box


def probe_region_degradation(crop: np.ndarray) -> DegradationSpec:
    axis = ink_axis(crop)
    if axis is not None:
        crop = axis.project(crop, min(axis.extent, 1.2 * axis.peak))
    arr = to_luma(crop)
    h, w = arr.shape
    if h < 6 or w < 6:
        return DegradationSpec(kind="mean_srgb", block_x=4.0, block_y=4.0)
    gx, gy = np.abs(np.diff(arr, axis=1)), np.abs(np.diff(arr, axis=0))
    px, py = gx.mean(axis=0), gy.mean(axis=1)
    bx, ox, sx_sc = _estimate_block_axis(px, 3, min(36, max(4, w // 2)))
    by, oy, sy_sc = _estimate_block_axis(py, 3, min(36, max(4, h // 2)))
    if sx_sc > 2.2 and sy_sc < 1.5:
        by, oy = bx, 0.0
    elif sy_sc > 2.2 and sx_sc < 1.5:
        bx, ox = by, 0.0
    bx, ox = _refine_float_period(px, bx, ox)
    by, oy = _refine_float_period(py, by, oy)
    flat_s, bg_std, bmeans = _block_flatness(arr, bx, by, ox % bx, oy % by, 3.0)
    flat_r, _, _ = _block_flatness(arr, bx, by, ox % bx, oy % by, 8.0)
    ad = abs(bx - by)
    if 0.5 <= ad <= 2.0:
        sq = bx if sx_sc >= sy_sc else by
        sq_i = max(3, int(round(sq)))
        sq_ox = ox % sq if sx_sc >= sy_sc else _estimate_block_axis(px, sq_i, sq_i)[1] % sq
        sq_oy = _estimate_block_axis(py, sq_i, sq_i)[1] % sq if sx_sc >= sy_sc else oy % sq
        sf, sbg, sm = _block_flatness(arr, sq, sq, sq_ox, sq_oy, 3.0)
        sr, _, _ = _block_flatness(arr, sq, sq, sq_ox, sq_oy, 8.0)
        if sf > flat_s + 0.01 or (sr >= flat_r - 0.02 and sr >= 0.88):
            bx, by, ox, oy, flat_s, bg_std, flat_r, bmeans = sq, sq, sq_ox, sq_oy, sf, sbg, sr, sm
    elif ad > 2.0:
        sq = min(bx, by)
        sf, sbg, sm = _block_flatness(arr, sq, sq, ox % sq, oy % sq, 3.0)
        sr, _, _ = _block_flatness(arr, sq, sq, ox % sq, oy % sq, 8.0)
        if sf > flat_s + 0.01 or (abs(sf - flat_s) <= 0.01 and sf >= 0.90):
            bx, by, ox, oy, flat_s, bg_std, flat_r, bmeans = sq, sq, ox % sq, oy % sq, sf, sbg, sr, sm
    ink_m = np.abs(arr - float(np.median(arr))) > 15.0
    contrast = max(1.0, float(np.percentile(arr, 98) - np.percentile(arr, 2)))
    tv_ratio = float(np.mean((np.pad(gx, ((0, 0), (0, 1))) + np.pad(gy, ((0, 1), (0, 0))))[ink_m])) / contrast if np.any(ink_m) else 0.0
    if (flat_s >= 0.72 and max(sx_sc, sy_sc) >= 1.6) or (flat_r >= 0.85 and max(sx_sc, sy_sc) >= 2.0):
        bg_l = float(np.clip(np.median(bmeans), 0.0, 255.0)) if bmeans.size else float(np.median(arr))
        mn_l, mx_l = (float(bmeans.min()), float(bmeans.max())) if bmeans.size else (float(arr.min()), float(arr.max()))
        dark = bg_l >= 127.0 or (bg_l - mn_l) >= (mx_l - bg_l)
        bg = int(round(bg_l))
        fg = (int(round(mn_l)) if (bg_l - mn_l) >= 60.0 else 0) if dark else (int(round(mx_l)) if (mx_l - bg_l) >= 60.0 else 255)
        inked = bmeans[np.abs(bmeans - bg_l) > max(18.0, abs(float(bg - fg)) * 0.12)]
        true_fg = 0.0 if dark else 255.0
        ext_r = float(np.mean(np.abs(inked - true_fg) <= 38.0)) if inked.size else 0.0
        avt = np.abs(bg_l - inked) / max(1.0, abs(bg_l - true_fg)) if inked.size else np.zeros(0, dtype=np.float32)
        is_pt = inked.size >= 4 and abs(bg_l - true_fg) >= 120.0 and (ext_r >= 0.35 or (min(bx, by) >= 8.0 and float(avt.max()) >= 0.78 and float(np.mean(avt >= 0.70)) >= 0.12))
        if is_pt:
            kind = "stochastic_point" if bg_std > 2.5 else "point_sample"
        else:
            kind = "jittered_mean" if bg_std > 1.8 else "mean_srgb"
            if crop.ndim == 3 and crop.shape[2] >= 3:
                from unmosaic.grid import estimate_neutral_ink_rgb
                bs = DegradationSpec(kind="mean_srgb", block_x=float(bx), block_y=float(by), offset_x=float(ox) % float(bx), offset_y=float(oy) % float(by))
                pts = np.asarray([np.median(crop[y0:y1, x0:x1, :3].astype(np.float32), axis=(0, 1)) for y0, y1, x0, x1 in block_boxes(h, w, bs)], dtype=np.float32)
                fg_e = estimate_neutral_ink_rgb(pts, dark_on_light=dark)[2]
                fg = int(round(fg_e)) if fg_e is not None else (0 if dark else 255)
            else:
                fg = 0 if dark else 255
        return DegradationSpec(kind=kind, block_x=round(float(bx), 4), block_y=round(float(by), 4), offset_x=round(float(ox) % float(bx), 4), offset_y=round(float(oy) % float(by), 4), noise_std=round(bg_std, 2), jitter_radius=2.0 if kind == "jittered_mean" else 0.0, fg=fg, bg=bg)
    bg = int(round(float(np.clip(np.percentile(arr, 98), 128.0, 255.0)))) if float(np.median(arr)) >= 127.0 else int(round(float(np.clip(np.percentile(arr, 2), 0.0, 40.0))))
    fg = 0 if bg >= 127 else 255
    if tv_ratio >= 0.52 and flat_s < 0.60:
        return DegradationSpec(kind="pixel_scatter", block_x=8.0, block_y=8.0, scatter_radius=3, fg=fg, bg=bg)
    est_s = round(float(np.clip(contrast / (math.sqrt(2.0 * math.pi) * max(1.0, float(max(gx.max() if gx.size else 1.0, gy.max() if gy.size else 1.0)))), 0.8, 6.0)) * 2.0) / 2.0
    effective, scatter, box = _blur_profile(arr, est_s)
    if box:
        return DegradationSpec(kind="box_blur", box_radius=box, box_passes=2, fg=fg, bg=bg)
    if scatter:
        sigma = round(math.sqrt(max(0.5, effective ** 2 - scatter * (scatter + 1) / 3)), 2)
        return DegradationSpec(kind="frosted_glass", sigma_x=sigma, sigma_y=sigma, scatter_radius=scatter, fg=fg, bg=bg)
    return DegradationSpec(kind="gaussian_blur", sigma_x=effective, sigma_y=effective, fg=fg, bg=bg)


def find_bubble_interior(rgb: np.ndarray) -> RegionBox | None:
    if rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.shape[0] < 48 or rgb.shape[1] < 96:
        return None
    h, w = rgb.shape[:2]
    arr = rgb[..., :3].astype(np.float32)
    border = np.median(np.concatenate([arr[:4].reshape(-1, 3), arr[:, :4].reshape(-1, 3)], axis=0), axis=0)
    interior = np.median(arr[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4].reshape(-1, 3), axis=0)
    if float(np.max(np.abs(border - interior))) <= 24.0:
        return None
    mask = np.max(np.abs(arr - interior[None, None, :]), axis=2) < 28.0
    cov = float(np.mean(mask))
    if cov < 0.45 or (float(interior.max() - interior.min()) < 12.0 and cov < 0.55):
        return None
    ys, xs = np.where(mask)
    x0, x1, y0, y1 = int(xs.min()) + 2, int(xs.max()) - 1, int(ys.min()) + 2, int(ys.max()) - 1
    return RegionBox(x=x0, y=y0, w=x1 - x0, h=y1 - y0) if (x1 - x0 >= 32 and y1 - y0 >= 24) else None


def find_bubble_interiors(rgb: np.ndarray) -> list[RegionBox]:
    single = find_bubble_interior(rgb)
    if single is not None:
        return [single]
    if rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.shape[0] < 48 or rgb.shape[1] < 96:
        return []
    arr = rgb[..., :3].astype(np.float32)
    border = np.median(np.concatenate([arr[:4].reshape(-1, 3), arr[:, :4].reshape(-1, 3)], axis=0), axis=0)
    tinted = ((arr.max(axis=2) - arr.min(axis=2)) >= 24.0) & (np.max(np.abs(arr - border[None, None, :]), axis=2) >= 28.0) & (arr.max(axis=2) >= 120.0)
    if int(tinted.sum()) < 400:
        return []
    fill = np.median(arr[tinted], axis=0)
    mask = np.max(np.abs(arr - fill[None, None, :]), axis=2) < 36.0
    ys = np.where(mask.sum(axis=1) >= 24)[0]
    if ys.size == 0:
        return []
    boxes: list[RegionBox] = []
    for band in np.split(ys, np.where(np.diff(ys) > 4)[0] + 1):
        if band.size < 24:
            continue
        ry0, ry1 = int(band[0]), int(band[-1]) + 1
        ca = np.where(mask[ry0:ry1].sum(axis=0) >= max(4, int(0.18 * (ry1 - ry0))))[0]
        for run in (np.split(ca, np.where(np.diff(ca) > 18)[0] + 1) if ca.size else ()):
            rx0, rx1 = int(run[0]), int(run[-1]) + 1
            if rx1 - rx0 >= 36 and rx1 - rx0 - 4 >= 32 and ry1 - ry0 - 4 >= 24:
                boxes.append(RegionBox(x=rx0 + 2, y=ry0 + 2, w=rx1 - rx0 - 4, h=ry1 - ry0 - 4))
    return sorted(boxes, key=lambda b: (b.y, b.x))


def split_text_lines(luma_crop: np.ndarray, spec: DegradationSpec, origin_x: int = 0, origin_y: int = 0) -> list[tuple[RegionBox, DegradationSpec]]:
    h, w = luma_crop.shape
    thr = max(18.0, abs(float(spec.bg - spec.fg)) * 0.12)
    act = np.where(np.any(np.abs(luma_crop - float(spec.bg)) > thr, axis=1))[0]
    if act.size == 0:
        return [(RegionBox(x=origin_x, y=origin_y, w=w, h=h), spec)]
    runs: list[list[int]] = []
    for g in np.split(act, np.where(np.diff(act) > 1)[0] + 1):
        r0, r1 = int(g[0]), int(g[-1]) + 1
        if runs and r0 - runs[-1][1] < max(10, int(round(spec.block_y * 1.1))):
            runs[-1][1] = r1
        else:
            runs.append([r0, r1])
    runs = [r for r in runs if r[1] - r[0] >= max(6, int(round(spec.block_y * 0.6)))]
    if len(runs) <= 1:
        return [(RegionBox(x=origin_x, y=origin_y, w=w, h=h), spec)]
    py, px = max(8, int(round(spec.block_y * 0.8))), max(8, int(round(spec.block_x * 0.8)))
    out: list[tuple[RegionBox, DegradationSpec]] = []
    for ry0, ry1 in runs:
        xs = np.where(np.any(np.abs(luma_crop[ry0:ry1] - float(spec.bg)) > thr, axis=0))[0]
        if xs.size == 0:
            continue
        lx0, lx1, ly0, ly1 = max(0, int(xs[0]) - px), min(w, int(xs[-1]) + 1 + px), max(0, ry0 - py), min(h, ry1 + py)
        local = replace(spec, offset_x=round((spec.offset_x - lx0) % spec.block_x, 4),
                        offset_y=round((spec.offset_y - ly0) % spec.block_y, 4))
        out.append((RegionBox(x=origin_x + lx0, y=origin_y + ly0, w=lx1 - lx0, h=ly1 - ly0), local))
    return out or [(RegionBox(x=origin_x, y=origin_y, w=w, h=h), spec)]


def _is_wechat_green_bubble(rgb_crop: np.ndarray) -> bool:
    if rgb_crop.ndim != 3 or rgb_crop.shape[2] < 3 or rgb_crop.size == 0:
        return False
    arr = rgb_crop[..., :3].astype(np.float32)
    g = arr[..., 1]
    return float(np.mean((g >= 58.0) & (g <= 248.0) & (np.abs(arr[..., 0] - (g * 0.609 + 9.7)) < 12.0) & (np.abs(arr[..., 2] - (g * 0.618 + 9.45)) < 12.0))) >= 0.45


def detect_regions(image_path: Path, *, rect: tuple[int, int, int, int] | None = None, scan_all: bool = False, mode_override: str = "auto", skip_wechat: bool = False) -> list[tuple[RegionBox, DegradationSpec, dict[str, Any]]]:
    del scan_all, skip_wechat
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    img, (h, w) = to_luma(rgb), rgb.shape[:2]
    def _mk(crop: np.ndarray) -> tuple[DegradationSpec, bool]:
        sp = probe_region_degradation(crop)
        if mode_override not in ("auto", "mosaic", "red"):
            sp.kind = "gaussian_blur" if mode_override == "blur" else mode_override
        return sp, _is_wechat_green_bubble(crop)
    if rect is not None:
        rx, ry = max(0, min(w - 1, int(rect[0]))), max(0, min(h - 1, int(rect[1])))
        rw, rh = max(1, min(w - rx, int(rect[2]))), max(1, min(h - ry, int(rect[3])))
        sp, wg = _mk(rgb[ry : ry + rh, rx : rx + rw])
        return [(RegionBox(rx, ry, rw, rh), sp, {"wechat_green": wg})]
    # A chromatic glyph on a uniform background can look like a small
    # colored bubble. Only skip bubble segmentation for a single ink axis.
    axis = ink_axis(rgb)
    bubbles = find_bubble_interiors(rgb)
    if axis is not None and not any(b.w * b.h >= .35 * h * w for b in bubbles):
        bubbles = []
    if bubbles:
        out: list[tuple[RegionBox, DegradationSpec, dict[str, Any]]] = []
        for bi, b in enumerate(bubbles):
            sp, wg = _mk(rgb[b.y : b.y + b.h, b.x : b.x + b.w])
            lines = split_text_lines(img[b.y : b.y + b.h, b.x : b.x + b.w], sp, origin_x=b.x, origin_y=b.y)
            out.extend((lb, ls, {"bubble_cropped": True, "bubble_id": bi, "wechat_green": wg and len(lines) == 1}) for lb, ls in lines)
        return out
    sp, wg = _mk(rgb)
    if axis is not None:
        img = axis.project(rgb, min(axis.extent, 1.2 * axis.peak))
    lines = split_text_lines(img, sp)
    return [(lb, ls, {"bubble_cropped": False, "wechat_green": wg and len(lines) == 1}) for lb, ls in lines]
