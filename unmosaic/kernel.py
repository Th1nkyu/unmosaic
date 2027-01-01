"""Unified deterministic and probabilistic marginalized forward kernel F_theta / P_theta."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from unmosaic.schema import BLUR_KINDS, DegradationSpec, ResidualMetrics, SlotCandidate

_INTERP_MAP = {"nearest": Image.Resampling.NEAREST, "bilinear": Image.Resampling.BILINEAR, "bicubic": Image.Resampling.BICUBIC, "area": Image.Resampling.BOX}


def to_luma(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        return arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114
    if arr.ndim in (2, 3):
        return arr
    raise ValueError(f"Unsupported image array shape: {arr.shape}")


def _srgb_to_linear(val: np.ndarray) -> np.ndarray: return np.power(np.clip(val, 0.0, 255.0) / 255.0, 2.2)
def _linear_to_srgb(val: np.ndarray) -> np.ndarray: return np.power(np.clip(val, 0.0, 1.0), 1.0 / 2.2) * 255.0


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float32)
    r = max(1, math.ceil(3.0 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1, dtype=np.float32) / float(sigma)) ** 2)
    return (k / np.sum(k)).astype(np.float32)


def separable_gaussian_blur(arr: np.ndarray, sigma_x: float, sigma_y: float, bg: float = 255.0) -> np.ndarray:
    return separable_filter(arr, gaussian_kernel_1d(sigma_x), gaussian_kernel_1d(sigma_y), bg)


def separable_filter(arr: np.ndarray, kx: np.ndarray, ky: np.ndarray, bg: float) -> np.ndarray:
    is_2d = arr.ndim == 2
    out = np.asarray(arr, dtype=np.float32)
    if is_2d:
        out = out[None, :, :]
    if out.ndim != 3:
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")
    if len(kx) > 1:
        rx = len(kx) // 2; w = out.shape[2]
        px = np.pad(out, ((0, 0), (0, 0), (rx, rx)), mode="constant", constant_values=float(bg))
        out = sum(wt * px[:, :, i : i + w] for i, wt in enumerate(kx))
    if len(ky) > 1:
        ry = len(ky) // 2; h = out.shape[1]
        py = np.pad(out, ((0, 0), (ry, ry), (0, 0)), mode="constant", constant_values=float(bg))
        out = sum(wt * py[:, i : i + h, :] for i, wt in enumerate(ky))
    return out[0] if is_2d else out


def prepare_blur(frames: list[np.ndarray], spec: DegradationSpec) -> tuple[list[np.ndarray], np.ndarray, float]:
    """Observation and matching 1-D ink kernel for a continuous, isotropic blur."""
    if not frames or any(frame.shape != frames[0].shape for frame in frames):
        raise ValueError("Blur frames must be nonempty and have matching dimensions")
    if spec.kind == "box_blur":
        kernel = np.ones(1, dtype=np.float32)
        radius, passes = spec.box_radius, spec.box_passes
    else:
        kernel = gaussian_kernel_1d(spec.sigma_x)
        radius, passes = 0, 0
        if spec.kind == "frosted_glass" and spec.scatter_radius:
            # Each jittered pixel samples a uniform square around its center.
            # Denoise after averaging frames and include that same filter in the PSF.
            radius, passes = spec.scatter_radius, 1
            smooth = min(1.5, 0.7 + 0.25 * radius)
            kernel = np.convolve(kernel, gaussian_kernel_1d(smooth))
            frames = [separable_gaussian_blur(np.mean(frames, axis=0), smooth, smooth, spec.bg)]
    if passes:
        box = np.full(2 * radius + 1, 1.0 / (2 * radius + 1), dtype=np.float32)
        for _ in range(passes):
            kernel = np.convolve(kernel, box)
    axis = np.arange(kernel.size) - kernel.size // 2
    return frames, kernel, math.sqrt(float(kernel @ (axis ** 2)))


def repeated_box_blur(arr: np.ndarray, radius: int, passes: int) -> np.ndarray:
    """Sliding square mean with replicated borders, independent of the mosaic grid."""
    if radius < 1 or passes < 1 or arr.ndim not in (2, 3):
        raise ValueError("Expected a 2D image or batch, positive radius and pass count")
    out = np.asarray(arr, dtype=np.float32)
    width = 2 * radius + 1
    for _ in range(passes):
        for axis in (-1, -2):
            plane = np.moveaxis(out, axis, -1)
            pad = [(0, 0)] * (plane.ndim - 1) + [(radius + 1, radius)]
            sums = np.cumsum(np.pad(plane, pad, mode="edge"), axis=-1, dtype=np.float64)
            out = np.moveaxis(((sums[..., width:] - sums[..., :-width]) / width).astype(np.float32), -1, axis)
    return out


def blur_expectation(arr: np.ndarray, spec: DegradationSpec, *, before_scatter: bool = False) -> np.ndarray:
    """Mean image under the specified blur, including the uniform displacement distribution."""
    linear = spec.colorspace == "linear"
    src = _srgb_to_linear(arr) if linear else arr
    bg = float(_srgb_to_linear(np.float32(spec.bg))) if linear else float(spec.bg)
    if spec.kind == "box_blur":
        out = repeated_box_blur(src, spec.box_radius, spec.box_passes)
    else:
        out = separable_gaussian_blur(src, spec.sigma_x, spec.sigma_y or spec.sigma_x, bg)
    if linear:
        out = _linear_to_srgb(out)
    if spec.kind == "frosted_glass" and not before_scatter and spec.scatter_radius:
        out = repeated_box_blur(out, spec.scatter_radius, 1)
    return out


def score_frosted_glass(batch: np.ndarray, observed: np.ndarray, spec: DegradationSpec) -> tuple[np.ndarray, np.ndarray]:
    """Marginalize independent square offsets for each pixel of each proposed line.

    The noise floor allows for quantization and rendering differences. Accumulate
    in log space so a bad match cannot underflow. Only one offset is live at a time.
    """
    if spec.kind != "frosted_glass" or batch.ndim != 3 or observed.shape != batch.shape[1:]:
        raise ValueError("Expected a frosted-glass batch and a matching luminance image")
    smooth = blur_expectation(batch, spec, before_scatter=True)
    r = spec.scatter_radius
    h, w = observed.shape
    padded = np.pad(smooth, ((0, 0), (r, r), (r, r)), mode="edge")
    sigma = max(1., math.hypot(spec.noise_std, spec.dither_bound / math.sqrt(3)))
    obs = np.asarray(observed, dtype=np.float64)
    log_prob = np.full(smooth.shape, -np.inf, dtype=np.float64)
    for y in range(2 * r + 1):
        for x in range(2 * r + 1):
            delta = (padded[:, y:y + h, x:x + w] - obs) / sigma
            np.logaddexp(log_prob, -0.5 * delta ** 2, out=log_prob)
    log_prob -= math.log((2 * r + 1) ** 2 * sigma * math.sqrt(2 * math.pi))
    expected = repeated_box_blur(smooth, r, 1) if r else smooth
    return log_prob.sum(axis=(1, 2)), expected


def block_boxes(height: int, width: int, spec: DegradationSpec) -> list[tuple[int, int, int, int]]:
    bx, by = float(spec.block_x), float(spec.block_y)
    ox, oy = float(spec.offset_x) % bx, float(spec.offset_y) % by
    ys, y = [], (oy - by if oy > 0.0 else 0.0)
    while y < height - 1e-6:
        ys.append(y); y += by
    xs, x = [], (ox - bx if ox > 0.0 else 0.0)
    while x < width - 1e-6:
        xs.append(x); x += bx
    boxes = []
    for y_s in ys:
        y0, y1 = max(0, int(math.floor(y_s + 1e-6))), min(height, int(math.floor(y_s + by + 1e-6)))
        if y1 <= y0:
            continue
        for x_s in xs:
            x0, x1 = max(0, int(math.floor(x_s + 1e-6))), min(width, int(math.floor(x_s + bx + 1e-6)))
            if x1 > x0:
                boxes.append((y0, y1, x0, x1))
    return boxes


def _jitter_offsets(radius: float, max_offsets: int = 25) -> list[tuple[int, int]]:
    r = max(1, int(math.ceil(radius)))
    pts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dy * dy + dx * dx <= radius * radius + 1e-6] or [(0, 0)]
    if len(pts) <= max_offsets:
        return pts
    st = max(1, int(math.ceil(math.sqrt(len(pts) / float(max_offsets)))))
    sub = [p for p in pts if (abs(p[0]) % st == 0 and abs(p[1]) % st == 0)]
    return (sub if (0, 0) in sub else sub + [(0, 0)])[:max_offsets]


def _integral_2d(batch: np.ndarray) -> np.ndarray:
    integ = np.zeros((batch.shape[0], batch.shape[1] + 1, batch.shape[2] + 1), dtype=np.float64)
    integ[:, 1:, 1:] = np.cumsum(np.cumsum(batch, axis=1, dtype=np.float64), axis=2, dtype=np.float64)
    return integ


def apply_forward(img: np.ndarray, spec: DegradationSpec, rng: np.random.Generator | None = None) -> np.ndarray:
    is_2d = img.ndim == 2 or (img.ndim == 3 and img.shape[2] in (3, 4))
    arr = to_luma(img)
    arr = arr[None, :, :] if is_2d else np.asarray(arr, dtype=np.float32)
    n, h, w = arr.shape
    gen = rng if rng is not None else np.random.default_rng(0)
    if spec.kind in ("gaussian_blur", "box_blur"):
        out = blur_expectation(arr, spec)
    elif spec.kind in ("pixel_scatter", "frosted_glass"):
        if spec.kind == "frosted_glass":
            arr = blur_expectation(arr, spec, before_scatter=True)
        r = max(1 if spec.kind == "pixel_scatter" else 0, spec.scatter_radius)
        out = arr[:, np.clip(np.arange(h)[:, None] + gen.integers(-r, r + 1, size=(h, w)), 0, h - 1), np.clip(np.arange(w)[None, :] + gen.integers(-r, r + 1, size=(h, w)), 0, w - 1)]
    else:
        boxes, out = block_boxes(h, w, spec), np.empty_like(arr, dtype=np.float32)
        if spec.kind == "mean_srgb":
            for y0, y1, x0, x1 in boxes:
                out[:, y0:y1, x0:x1] = np.mean(arr[:, y0:y1, x0:x1], axis=(1, 2))[:, None, None]
        elif spec.kind == "mean_linear":
            lin = _srgb_to_linear(arr)
            for y0, y1, x0, x1 in boxes:
                out[:, y0:y1, x0:x1] = _linear_to_srgb(np.mean(lin[:, y0:y1, x0:x1], axis=(1, 2)))[:, None, None]
        elif spec.kind == "point_sample":
            for y0, y1, x0, x1 in boxes:
                out[:, y0:y1, x0:x1] = arr[:, min(y1 - 1, y0 + int(math.floor((y1 - y0) * spec.sample_dy))), min(x1 - 1, x0 + int(math.floor((x1 - x0) * spec.sample_dx)))][:, None, None]
        elif spec.kind == "stochastic_point":
            for y0, y1, x0, x1 in boxes:
                bh, bw = y1 - y0, x1 - x0
                if 0.0 < spec.jitter_radius < min(bh, bw) * 0.5:
                    cy, cx, r = y0 + int(math.floor(bh * spec.sample_dy)), x0 + int(math.floor(bw * spec.sample_dx)), max(1, int(math.ceil(spec.jitter_radius)))
                    ly0, ly1, lx0, lx1 = max(0, cy - r), min(h, cy + r + 1), max(0, cx - r), min(w, cx + r + 1)
                else:
                    ly0, ly1, lx0, lx1 = y0, y1, x0, x1
                out[:, y0:y1, x0:x1] = arr[:, int(gen.integers(ly0, ly1)), int(gen.integers(lx0, lx1))][:, None, None]
        elif spec.kind == "jittered_mean":
            offs = _jitter_offsets(max(1.0, spec.jitter_radius), 49)
            for y0, y1, x0, x1 in boxes:
                dy, dx = offs[int(gen.integers(0, len(offs)))]
                jy0, jy1 = max(0, min(h - 1, y0 + dy)), max(1, min(h, y1 + dy))
                jx0, jx1 = max(0, min(w - 1, x0 + dx)), max(1, min(w, x1 + dx))
                if jy1 <= jy0: jy0, jy1 = y0, y1
                if jx1 <= jx0: jx0, jx1 = x0, x1
                out[:, y0:y1, x0:x1] = np.mean(arr[:, jy0:jy1, jx0:jx1], axis=(1, 2))[:, None, None]
    if spec.noise_std > 0.0:
        out = out + gen.normal(0.0, spec.noise_std, size=out.shape).astype(np.float32)
    if spec.dither_bound > 0.0:
        out = out + gen.uniform(-spec.dither_bound, spec.dither_bound, size=out.shape).astype(np.float32)
    out = np.clip(out, 0.0, 255.0)
    if not (math.isclose(spec.scale_x, 1.0, abs_tol=1e-6) and math.isclose(spec.scale_y, 1.0, abs_tol=1e-6)):
        nw, nh = max(1, int(round(w * spec.scale_x))), max(1, int(round(h * spec.scale_y)))
        rs = np.empty((n, nh, nw), dtype=np.float32)
        for i in range(n):
            rs[i] = np.asarray(Image.fromarray(out[i].astype(np.uint8)).resize((nw, nh), resample=_INTERP_MAP[spec.resize_interp]), dtype=np.float32)
        out = rs
    return out[0] if is_2d else out


def extract_block_values(img: np.ndarray, spec: DegradationSpec) -> np.ndarray:
    arr = to_luma(img)
    arr = arr[0] if arr.ndim == 3 else arr
    return np.array([float(np.mean(arr[y0:y1, x0:x1])) for y0, y1, x0, x1 in block_boxes(arr.shape[0], arr.shape[1], spec)], dtype=np.float32)


def _soft_hist_from_samples(samples: np.ndarray, n_bins: int) -> np.ndarray:
    pos = np.clip(samples / (255.0 / max(1, n_bins - 1)), 0.0, float(n_bins - 1) - 1e-6)
    lo = pos.astype(np.int32)
    frac, hi = (pos - lo).astype(np.float32), np.minimum(lo + 1, n_bins - 1)
    out = np.zeros((*samples.shape[:-1], n_bins), dtype=np.float32)
    of, s_cnt = out.reshape(-1, n_bins), samples.shape[-1]
    rows = np.arange(of.shape[0])[:, None]
    np.add.at(of, (rows, lo.reshape(-1, s_cnt)), 1.0 - frac.reshape(-1, s_cnt))
    np.add.at(of, (rows, hi.reshape(-1, s_cnt)), frac.reshape(-1, s_cnt))
    of /= max(1, s_cnt)
    return out


def build_block_distributions(batch: np.ndarray, spec: DegradationSpec, n_bins: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(batch, dtype=np.float32)
    arr = arr[None, :, :] if arr.ndim == 2 else arr
    n, h, w = arr.shape
    boxes = block_boxes(h, w, spec)
    hists, mn_v, mx_v = np.zeros((n, len(boxes), n_bins), dtype=np.float32), np.empty((n, len(boxes)), dtype=np.float32), np.empty((n, len(boxes)), dtype=np.float32)
    if spec.kind == "jittered_mean":
        offs, integ = _jitter_offsets(max(1.0, spec.jitter_radius), 25), _integral_2d(arr)
        for k, (y0, y1, x0, x1) in enumerate(boxes):
            means = np.empty((n, len(offs)), dtype=np.float32)
            for oi, (dy, dx) in enumerate(offs):
                jy0, jy1 = max(0, min(h - 1, y0 + dy)), max(1, min(h, y1 + dy))
                jx0, jx1 = max(0, min(w - 1, x0 + dx)), max(1, min(w, x1 + dx))
                if jy1 <= jy0: jy0, jy1 = y0, y1
                if jx1 <= jx0: jx0, jx1 = x0, x1
                means[:, oi] = ((integ[:, jy1, jx1] - integ[:, jy0, jx1] - integ[:, jy1, jx0] + integ[:, jy0, jx0]) / float((jy1 - jy0) * (jx1 - jx0))).astype(np.float32)
            mn_v[:, k], mx_v[:, k], hists[:, k] = means.min(axis=1), means.max(axis=1), _soft_hist_from_samples(means, n_bins)
        return hists, mn_v, mx_v
    if spec.kind == "frosted_glass":
        arr = blur_expectation(arr, spec, before_scatter=True)
    if spec.kind in ("pixel_scatter", "frosted_glass"):
        r, integ = max(1, spec.scatter_radius), _integral_2d(arr)
        yy0, yy1, xx0, xx1 = np.maximum(0, np.arange(h) - r), np.minimum(h, np.arange(h) + r + 1), np.maximum(0, np.arange(w) - r), np.minimum(w, np.arange(w) + r + 1)
        nbr = ((integ[:, yy1[:, None], xx1[None, :]] - integ[:, yy0[:, None], xx1[None, :]] - integ[:, yy1[:, None], xx0[None, :]] + integ[:, yy0[:, None], xx0[None, :]]) / (((yy1 - yy0)[:, None] * (xx1 - xx0)[None, :]).astype(np.float64))[None]).astype(np.float32)
        for k, (y0, y1, x0, x1) in enumerate(boxes):
            patch = nbr[:, y0:y1, x0:x1].reshape(n, -1)
            bexp = patch.mean(axis=1, keepdims=True)
            sd = arr[:, max(0, y0 - r) : min(h, y1 + r), max(0, x0 - r) : min(w, x1 + r)].reshape(n, -1).std(axis=1, keepdims=True) / max(1.0, math.sqrt(patch.shape[1]))
            smp = np.clip(np.concatenate([bexp - sd, bexp, bexp + sd], axis=1), 0.0, 255.0)
            mn_v[:, k], mx_v[:, k], hists[:, k] = np.clip(bexp[:, 0] - 2.0 * sd[:, 0], 0.0, 255.0), np.clip(bexp[:, 0] + 2.0 * sd[:, 0], 0.0, 255.0), _soft_hist_from_samples(smp, n_bins)
        return hists, mn_v, mx_v
    for k, (y0, y1, x0, x1) in enumerate(boxes):
        bh, bw = y1 - y0, x1 - x0
        if spec.kind == "stochastic_point" and 0.0 < spec.jitter_radius < min(bh, bw) * 0.5:
            cy, cx, r = y0 + int(math.floor(bh * spec.sample_dy)), x0 + int(math.floor(bw * spec.sample_dx)), max(1, int(math.ceil(spec.jitter_radius)))
            patch = arr[:, max(0, cy - r) : min(h, cy + r + 1), max(0, cx - r) : min(w, cx + r + 1)].reshape(n, -1)
        else:
            patch = arr[:, y0:y1, x0:x1].reshape(n, -1)
        mn_v[:, k], mx_v[:, k], hists[:, k] = patch.min(axis=1), patch.max(axis=1), _soft_hist_from_samples(patch, n_bins)
    return hists, mn_v, mx_v


def score_marginal_log_likelihood(obs_vals: np.ndarray, hists: np.ndarray, min_vals: np.ndarray, max_vals: np.ndarray, obs_sigma: float = 12.0, dither_bound: float = 0.0) -> np.ndarray:
    obs, n_bins = np.asarray(obs_vals, dtype=np.float32), hists.shape[2]
    eff_s = max(float(obs_sigma), 255.0 / max(1, n_bins) * 0.65)
    wt = np.exp(-0.5 * ((obs[:, None] - np.linspace(0.0, 255.0, n_bins, dtype=np.float32)[None, :]) / eff_s) ** 2).astype(np.float32)
    log_p = np.log(np.maximum(np.einsum("nkb,kb->nk", hists, wt), 1e-9)).sum(axis=1)
    tol = 3.0 * eff_s + float(dither_bound)
    viol = np.maximum(0.0, min_vals - tol - obs[None, :]) + np.maximum(0.0, obs[None, :] - (max_vals + tol))
    return (log_p - (0.5 * (viol / eff_s) ** 2).sum(axis=1)).astype(np.float32)


def default_psf_sigmas(spec: DegradationSpec, *, auto_escalated: bool = False) -> tuple[float, float]:
    so = max(0.035, (float(spec.noise_std) + 0.6 * float(spec.dither_bound)) / 255.0)
    sp = 0.45 if (auto_escalated and float(spec.jitter_radius) <= 0.0) else max(0.35, 0.5 * float(spec.jitter_radius))
    return float(so), float(sp)


def score_continuous_psf_nll(obs_stack: np.ndarray, pred_alpha: np.ndarray, grad2_alpha: np.ndarray, *, sigma_obs: float = 0.04, sigma_pos: float = 0.45) -> float:
    so, sp = max(1e-3, float(sigma_obs)), max(0.0, float(sigma_pos))
    obs = np.asarray(obs_stack, dtype=np.float32)
    obs = obs[None, :, :] if obs.ndim == 2 else obs
    var = np.maximum(1e-6, max(1e-6, so * so) + (sp * sp) * np.asarray(grad2_alpha, dtype=np.float32)[None, :, :])
    diff = np.asarray(pred_alpha, dtype=np.float32)[None, :, :] - obs
    return float(np.sum(0.5 * ((diff * diff) / var + np.log(2.0 * math.pi * var)), dtype=np.float64))


def score_residual(pred: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None, spec: DegradationSpec | None = None) -> ResidualMetrics:
    p, t = to_luma(pred), to_luma(target)
    if p.shape != t.shape:
        p = np.asarray(Image.fromarray(np.clip(p, 0.0, 255.0).astype(np.uint8), mode="L").resize((t.shape[1], t.shape[0]), Image.Resampling.BILINEAR), dtype=np.float32)
    diff = p - t
    sel = (diff[np.asarray(mask, dtype=bool)] if np.any(mask) else diff.ravel()) if mask is not None else diff.ravel()
    berrs = [round(float(np.sqrt(np.mean(diff[y0:y1, x0:x1] ** 2))), 4) for y0, y1, x0, x1 in block_boxes(t.shape[0], t.shape[1], spec)] if (spec is not None and spec.kind not in BLUR_KINDS) else []
    return ResidualMetrics(rmse=float(np.sqrt(np.mean(sel * sel))), mae=float(np.mean(np.abs(sel))), max_err=float(np.max(np.abs(sel))), block_errors=berrs)


def calibrate_ties(scores: np.ndarray, chars: list[str], *, margin: float = 0.0, min_gap: float = 0.5, is_log_lik: bool = False, top_n: int = 12, max_credible: int | None = None) -> tuple[str, int, float, bool, list[str], list[SlotCandidate]]:
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0 or len(chars) != s.size:
        raise ValueError("scores and chars must be non-empty and equal length")
    limit = s.size if max_credible is None else max(1, int(max_credible))
    if is_log_lik:
        order = np.argsort(-s, kind="stable")
        best, second = float(s[order[0]]), float(s[order[1]]) if s.size > 1 else float(s[order[0]]) - 100.0
        probs = np.exp(np.clip(s[order] - best, -80.0, 0.0)); probs /= np.sum(probs)
        cutoff = min(s.size - 1, int(np.searchsorted(np.cumsum(probs), 0.95)))
        k_cred = int(np.count_nonzero(probs >= probs[cutoff]))
        tied = int(np.count_nonzero(s >= best - max(float(margin), 1e-4)))
        return chars[int(order[0])], tied, float(best - second), (k_cred > 1 or float(probs[0]) < 0.80), [chars[i] for i in order[:min(k_cred, limit)]], [SlotCandidate(char=chars[int(order[i])], score=float(s[order[i]]), prob=float(probs[i])) for i in range(min(top_n, s.size))]
    order = np.argsort(s)
    best, second = float(s[order[0]]), float(s[order[1]]) if s.size > 1 else float(s[order[0]]) + 100.0
    tied = int(np.count_nonzero(s <= best + max(float(margin), 0.05 * best, 1e-6)))
    return chars[int(order[0])], tied, float(second - best), (tied > 1 or (second - best) < float(min_gap)), [chars[int(i)] for i in order[: min(tied, limit)]], [SlotCandidate(char=chars[int(order[i])], score=float(s[order[i]])) for i in range(min(top_n, s.size))]


def render_diff_image(target: np.ndarray, candidates: list[tuple[str, np.ndarray, float]], out_path: Path) -> Path:
    t, pad, lh = to_luma(target), 8, 18
    h, w = t.shape
    row_h = h + lh + pad
    canvas = Image.new("RGB", (max(w * 2 + pad * 3, 280), pad + (1 + len(candidates)) * row_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    _rgb = lambda a: Image.fromarray(np.stack([np.clip(a, 0.0, 255.0).astype(np.uint8)] * 3, axis=-1))
    draw.text((pad, pad), "TARGET", fill=(230, 230, 235)); canvas.paste(_rgb(t), (pad, pad + lh))
    base = np.clip(t, 0.0, 255.0)
    for idx, (label, pred, score) in enumerate(candidates, start=1):
        p = to_luma(pred)
        if p.shape != t.shape:
            p = np.asarray(Image.fromarray(np.clip(p, 0.0, 255.0).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
        y_top = pad + idx * row_h
        draw.text((pad, y_top), f"#{idx} {label}  score={score:.3f}", fill=(210, 225, 255)); canvas.paste(_rgb(p), (pad, y_top + lh))
        err = np.clip(np.abs(p - t) * 2.0, 0.0, 255.0)
        heat = np.stack([np.clip(base * 0.5 + err, 0.0, 255.0), np.clip(base * (1.0 - err / 255.0 * 0.7), 0.0, 255.0), np.clip(base * (1.0 - err / 255.0 * 0.7), 0.0, 255.0)], axis=-1).astype(np.uint8)
        canvas.paste(Image.fromarray(heat), (pad * 2 + w, y_top + lh))
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True); canvas.save(out_path)
    return out_path
