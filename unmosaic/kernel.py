"""Unified deterministic and probabilistic marginalized forward kernel F_theta / P_theta."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from unmosaic.schema import DegradationSpec, ResidualMetrics, SlotCandidate

_INTERP_MAP = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "area": Image.Resampling.BOX,
}


def to_luma(img: np.ndarray) -> np.ndarray:
    """Convert grayscale, RGB, or RGBA image array to BT.601 float32 in [0, 255]."""
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        rgb = arr[..., :3]
        return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    if arr.ndim == 3:
        # Batch of grayscale images (N, H, W)
        return arr
    raise ValueError(f"Unsupported image array shape: {arr.shape}")


def _srgb_to_linear(val: np.ndarray) -> np.ndarray:
    return np.power(np.clip(val, 0.0, 255.0) / 255.0, 2.2)


def _linear_to_srgb(val: np.ndarray) -> np.ndarray:
    return np.power(np.clip(val, 0.0, 1.0), 1.0 / 2.2) * 255.0


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """Normalized 1D Gaussian kernel truncated at ceil(3 * sigma)."""
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float32)
    radius = max(1, math.ceil(3.0 * sigma))
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (coords / float(sigma)) ** 2)
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def separable_gaussian_blur(
    arr: np.ndarray,
    sigma_x: float,
    sigma_y: float,
    bg: float = 255.0,
) -> np.ndarray:
    """Pure-NumPy vectorized separable Gaussian blur for 2D (H, W) or 3D (N, H, W) arrays."""
    is_2d = arr.ndim == 2
    x = np.asarray(arr, dtype=np.float32)
    if is_2d:
        x = x[None, :, :]
    if x.ndim != 3:
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")

    out = x
    if sigma_x > 0.0:
        kx = gaussian_kernel_1d(sigma_x)
        rx = len(kx) // 2
        px = np.pad(out, ((0, 0), (0, 0), (rx, rx)), mode="constant", constant_values=float(bg))
        w = out.shape[2]
        acc = np.zeros_like(out, dtype=np.float32)
        for i, weight in enumerate(kx):
            acc += weight * px[:, :, i : i + w]
        out = acc

    if sigma_y > 0.0:
        ky = gaussian_kernel_1d(sigma_y)
        ry = len(ky) // 2
        py = np.pad(out, ((0, 0), (ry, ry), (0, 0)), mode="constant", constant_values=float(bg))
        h = out.shape[1]
        acc = np.zeros_like(out, dtype=np.float32)
        for i, weight in enumerate(ky):
            acc += weight * py[:, i : i + h, :]
        out = acc

    return out[0] if is_2d else out


def block_boxes(height: int, width: int, spec: DegradationSpec) -> list[tuple[int, int, int, int]]:
    """Return integer (y0, y1, x0, x1) spans covering the image under the block grid."""
    bx = float(spec.block_x)
    by = float(spec.block_y)
    ox = float(spec.offset_x) % bx
    oy = float(spec.offset_y) % by

    y_starts: list[float] = []
    y = oy - by if oy > 0.0 else 0.0
    while y < height - 1e-6:
        y_starts.append(y)
        y += by

    x_starts: list[float] = []
    x = ox - bx if ox > 0.0 else 0.0
    while x < width - 1e-6:
        x_starts.append(x)
        x += bx

    boxes: list[tuple[int, int, int, int]] = []
    for ys in y_starts:
        y0 = max(0, int(math.floor(ys + 1e-6)))
        y1 = min(height, int(math.floor(ys + by + 1e-6)))
        if y1 <= y0:
            continue
        for xs in x_starts:
            x0 = max(0, int(math.floor(xs + 1e-6)))
            x1 = min(width, int(math.floor(xs + bx + 1e-6)))
            if x1 <= x0:
                continue
            boxes.append((y0, y1, x0, x1))
    return boxes


def _resize_batch(arr: np.ndarray, scale_x: float, scale_y: float, interp: str) -> np.ndarray:
    if math.isclose(scale_x, 1.0, abs_tol=1e-6) and math.isclose(scale_y, 1.0, abs_tol=1e-6):
        return arr
    resample = _INTERP_MAP[interp]
    n, h, w = arr.shape
    new_w = max(1, int(round(w * scale_x)))
    new_h = max(1, int(round(h * scale_y)))
    out = np.empty((n, new_h, new_w), dtype=np.float32)
    for i in range(n):
        im = Image.fromarray(np.clip(arr[i], 0.0, 255.0).astype(np.uint8))
        out[i] = np.asarray(im.resize((new_w, new_h), resample=resample), dtype=np.float32)
    return out


def _jitter_offsets(radius: float, max_offsets: int = 25) -> list[tuple[int, int]]:
    r = max(1, int(math.ceil(radius)))
    pts = [
        (dy, dx)
        for dy in range(-r, r + 1)
        for dx in range(-r, r + 1)
        if dy * dy + dx * dx <= radius * radius + 1e-6
    ]
    if not pts:
        return [(0, 0)]
    if len(pts) <= max_offsets:
        return pts
    stride = max(1, int(math.ceil(math.sqrt(len(pts) / float(max_offsets)))))
    sub = [p for p in pts if (abs(p[0]) % stride == 0 and abs(p[1]) % stride == 0)]
    if (0, 0) not in sub:
        sub.append((0, 0))
    return sub[:max_offsets]


def _integral_2d(batch: np.ndarray) -> np.ndarray:
    """Padded 2D integral image of shape (N, H+1, W+1) for O(1) rectangle sums."""
    n, h, w = batch.shape
    integ = np.zeros((n, h + 1, w + 1), dtype=np.float64)
    integ[:, 1:, 1:] = np.cumsum(np.cumsum(batch, axis=1, dtype=np.float64), axis=2, dtype=np.float64)
    return integ


def apply_forward(
    img: np.ndarray,
    spec: DegradationSpec,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply deterministic or stochastic forward degradation + optional post resize."""
    is_2d = img.ndim == 2 or (img.ndim == 3 and img.shape[2] in (3, 4))
    arr = to_luma(img)
    if is_2d:
        arr = arr[None, :, :]
    arr = np.asarray(arr, dtype=np.float32)
    n, h, w = arr.shape
    gen = rng if rng is not None else np.random.default_rng(0)

    if spec.kind == "gaussian_blur":
        sx = spec.sigma_x if spec.sigma_x > 0.0 else 0.0
        sy = spec.sigma_y if spec.sigma_y > 0.0 else sx
        if spec.colorspace == "linear":
            lin = _srgb_to_linear(arr)
            bg_lin = float(_srgb_to_linear(np.array([spec.bg], dtype=np.float32))[0])
            out = _linear_to_srgb(separable_gaussian_blur(lin, sx, sy, bg=bg_lin))
        else:
            out = separable_gaussian_blur(arr, sx, sy, bg=float(spec.bg))
    elif spec.kind == "pixel_scatter":
        r = max(1, spec.scatter_radius)
        ys = np.arange(h)[:, None] + gen.integers(-r, r + 1, size=(h, w))
        xs = np.arange(w)[None, :] + gen.integers(-r, r + 1, size=(h, w))
        ys = np.clip(ys, 0, h - 1)
        xs = np.clip(xs, 0, w - 1)
        out = arr[:, ys, xs]
    else:
        boxes = block_boxes(h, w, spec)
        out = np.empty_like(arr, dtype=np.float32)
        if spec.kind == "mean_srgb":
            for y0, y1, x0, x1 in boxes:
                val = np.mean(arr[:, y0:y1, x0:x1], axis=(1, 2))
                out[:, y0:y1, x0:x1] = val[:, None, None]
        elif spec.kind == "mean_linear":
            lin = _srgb_to_linear(arr)
            for y0, y1, x0, x1 in boxes:
                val = _linear_to_srgb(np.mean(lin[:, y0:y1, x0:x1], axis=(1, 2)))
                out[:, y0:y1, x0:x1] = val[:, None, None]
        elif spec.kind == "point_sample":
            for y0, y1, x0, x1 in boxes:
                sy = min(y1 - 1, y0 + int(math.floor((y1 - y0) * spec.sample_dy)))
                sx = min(x1 - 1, x0 + int(math.floor((x1 - x0) * spec.sample_dx)))
                out[:, y0:y1, x0:x1] = arr[:, sy, sx][:, None, None]
        elif spec.kind == "stochastic_point":
            for y0, y1, x0, x1 in boxes:
                bh, bw = y1 - y0, x1 - x0
                if 0.0 < spec.jitter_radius < min(bh, bw) * 0.5:
                    cy = y0 + int(math.floor(bh * spec.sample_dy))
                    cx = x0 + int(math.floor(bw * spec.sample_dx))
                    r = max(1, int(math.ceil(spec.jitter_radius)))
                    ly0, ly1 = max(0, cy - r), min(h, cy + r + 1)
                    lx0, lx1 = max(0, cx - r), min(w, cx + r + 1)
                else:
                    ly0, ly1, lx0, lx1 = y0, y1, x0, x1
                sy = int(gen.integers(ly0, ly1))
                sx = int(gen.integers(lx0, lx1))
                out[:, y0:y1, x0:x1] = arr[:, sy, sx][:, None, None]
        elif spec.kind == "jittered_mean":
            jr = max(1.0, spec.jitter_radius)
            offsets = _jitter_offsets(jr, max_offsets=49)
            for y0, y1, x0, x1 in boxes:
                dy, dx = offsets[int(gen.integers(0, len(offsets)))]
                jy0, jy1 = max(0, min(h - 1, y0 + dy)), max(1, min(h, y1 + dy))
                jx0, jx1 = max(0, min(w - 1, x0 + dx)), max(1, min(w, x1 + dx))
                if jy1 <= jy0:
                    jy0, jy1 = y0, y1
                if jx1 <= jx0:
                    jx0, jx1 = x0, x1
                val = np.mean(arr[:, jy0:jy1, jx0:jx1], axis=(1, 2))
                out[:, y0:y1, x0:x1] = val[:, None, None]

    if spec.noise_std > 0.0:
        out = out + gen.normal(0.0, spec.noise_std, size=out.shape).astype(np.float32)
    if spec.dither_bound > 0.0:
        out = out + gen.uniform(-spec.dither_bound, spec.dither_bound, size=out.shape).astype(np.float32)
    out = np.clip(out, 0.0, 255.0)
    out = _resize_batch(out, spec.scale_x, spec.scale_y, spec.resize_interp)
    return out[0] if is_2d else out


def extract_block_values(img: np.ndarray, spec: DegradationSpec) -> np.ndarray:
    """Extract a length-K vector of observed block intensities matching build_block_distributions."""
    arr = to_luma(img)
    if arr.ndim == 3:
        arr = arr[0]
    h, w = arr.shape
    boxes = block_boxes(h, w, spec)
    vals = np.empty(len(boxes), dtype=np.float32)
    for k, (y0, y1, x0, x1) in enumerate(boxes):
        vals[k] = float(np.mean(arr[y0:y1, x0:x1]))
    return vals


def _soft_bin_centers(n_bins: int) -> np.ndarray:
    return np.linspace(0.0, 255.0, n_bins, dtype=np.float32)


def _soft_hist_from_samples(samples: np.ndarray, n_bins: int) -> np.ndarray:
    """Convert sample values (..., S) in [0, 255] into normalized soft-binned histograms (..., n_bins)."""
    centers = _soft_bin_centers(n_bins)
    step = 255.0 / max(1, n_bins - 1)
    # Linear tent kernel assigns each sample across its two nearest bins.
    pos = np.clip(samples / step, 0.0, float(n_bins - 1) - 1e-6)
    lo = pos.astype(np.int32)
    frac = (pos - lo).astype(np.float32)
    hi = np.minimum(lo + 1, n_bins - 1)

    flat_shape = samples.shape[:-1]
    s_cnt = samples.shape[-1]
    out = np.zeros((*flat_shape, n_bins), dtype=np.float32)
    lo_f = lo.reshape(-1, s_cnt)
    hi_f = hi.reshape(-1, s_cnt)
    fr_f = frac.reshape(-1, s_cnt)
    out_f = out.reshape(-1, n_bins)
    rows = np.arange(out_f.shape[0])[:, None]
    np.add.at(out_f, (rows, lo_f), 1.0 - fr_f)
    np.add.at(out_f, (rows, hi_f), fr_f)
    out_f /= max(1, s_cnt)
    return out


def build_block_distributions(
    batch: np.ndarray,
    spec: DegradationSpec,
    n_bins: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute marginalized per-block intensity distributions (hists, min_vals, max_vals)."""
    arr = np.asarray(batch, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    n, h, w = arr.shape
    boxes = block_boxes(h, w, spec)
    k_cnt = len(boxes)

    hists = np.zeros((n, k_cnt, n_bins), dtype=np.float32)
    min_vals = np.empty((n, k_cnt), dtype=np.float32)
    max_vals = np.empty((n, k_cnt), dtype=np.float32)

    if spec.kind == "jittered_mean":
        jr = max(1.0, spec.jitter_radius)
        offsets = _jitter_offsets(jr, max_offsets=25)
        integ = _integral_2d(arr)
        for k, (y0, y1, x0, x1) in enumerate(boxes):
            means = np.empty((n, len(offsets)), dtype=np.float32)
            for oi, (dy, dx) in enumerate(offsets):
                jy0, jy1 = max(0, min(h - 1, y0 + dy)), max(1, min(h, y1 + dy))
                jx0, jx1 = max(0, min(w - 1, x0 + dx)), max(1, min(w, x1 + dx))
                if jy1 <= jy0:
                    jy0, jy1 = y0, y1
                if jx1 <= jx0:
                    jx0, jx1 = x0, x1
                area = float((jy1 - jy0) * (jx1 - jx0))
                rect_sum = (
                    integ[:, jy1, jx1]
                    - integ[:, jy0, jx1]
                    - integ[:, jy1, jx0]
                    + integ[:, jy0, jx0]
                )
                means[:, oi] = (rect_sum / area).astype(np.float32)
            min_vals[:, k] = means.min(axis=1)
            max_vals[:, k] = means.max(axis=1)
            hists[:, k, :] = _soft_hist_from_samples(means, n_bins)
        return hists, min_vals, max_vals

    if spec.kind == "pixel_scatter":
        r = max(1, spec.scatter_radius)
        # Separable box filter over intensity + min/max envelopes gives the expected scattered block mean distribution.
        integ = _integral_2d(arr)
        # For each block, gather the exact neighborhood-averaged expectations across pixels inside the block.
        # Compute per-pixel neighborhood mean via integral image, then average over each block for mean & bounds.
        yy0 = np.maximum(0, np.arange(h) - r)
        yy1 = np.minimum(h, np.arange(h) + r + 1)
        xx0 = np.maximum(0, np.arange(w) - r)
        xx1 = np.minimum(w, np.arange(w) + r + 1)
        areas = ((yy1 - yy0)[:, None] * (xx1 - xx0)[None, :]).astype(np.float64)
        nbr_sum = (
            integ[:, yy1[:, None], xx1[None, :]]
            - integ[:, yy0[:, None], xx1[None, :]]
            - integ[:, yy1[:, None], xx0[None, :]]
            + integ[:, yy0[:, None], xx0[None, :]]
        )
        nbr_mean = (nbr_sum / areas[None, :, :]).astype(np.float32)
        for k, (y0, y1, x0, x1) in enumerate(boxes):
            patch = nbr_mean[:, y0:y1, x0:x1].reshape(n, -1)
            block_exp = patch.mean(axis=1, keepdims=True)
            # Spread slightly to model finite-sample scatter variance across block pixels.
            sy0, sy1 = max(0, y0 - r), min(h, y1 + r)
            sx0, sx1 = max(0, x0 - r), min(w, x1 + r)
            src_patch = arr[:, sy0:sy1, sx0:sx1].reshape(n, -1)
            std_est = src_patch.std(axis=1, keepdims=True) / max(1.0, math.sqrt(patch.shape[1]))
            samples = np.concatenate([block_exp - std_est, block_exp, block_exp + std_est], axis=1)
            samples = np.clip(samples, 0.0, 255.0)
            min_vals[:, k] = np.clip(block_exp[:, 0] - 2.0 * std_est[:, 0], 0.0, 255.0)
            max_vals[:, k] = np.clip(block_exp[:, 0] + 2.0 * std_est[:, 0], 0.0, 255.0)
            hists[:, k, :] = _soft_hist_from_samples(samples, n_bins)
        return hists, min_vals, max_vals

    # Default / stochastic_point / point_sample / mean_srgb / mean_linear
    for k, (y0, y1, x0, x1) in enumerate(boxes):
        bh, bw = y1 - y0, x1 - x0
        if spec.kind == "stochastic_point" and 0.0 < spec.jitter_radius < min(bh, bw) * 0.5:
            cy = y0 + int(math.floor(bh * spec.sample_dy))
            cx = x0 + int(math.floor(bw * spec.sample_dx))
            r = max(1, int(math.ceil(spec.jitter_radius)))
            ly0, ly1 = max(0, cy - r), min(h, cy + r + 1)
            lx0, lx1 = max(0, cx - r), min(w, cx + r + 1)
            patch = arr[:, ly0:ly1, lx0:lx1].reshape(n, -1)
        else:
            patch = arr[:, y0:y1, x0:x1].reshape(n, -1)
        min_vals[:, k] = patch.min(axis=1)
        max_vals[:, k] = patch.max(axis=1)
        hists[:, k, :] = _soft_hist_from_samples(patch, n_bins)
    return hists, min_vals, max_vals


def score_marginal_log_likelihood(
    obs_vals: np.ndarray,
    hists: np.ndarray,
    min_vals: np.ndarray,
    max_vals: np.ndarray,
    obs_sigma: float = 12.0,
    dither_bound: float = 0.0,
) -> np.ndarray:
    """Compute summed marginal log-likelihood log P(obs | candidate) across K blocks."""
    obs = np.asarray(obs_vals, dtype=np.float32)
    n, k_cnt, n_bins = hists.shape
    centers = _soft_bin_centers(n_bins)
    eff_sigma = max(float(obs_sigma), 255.0 / max(1, n_bins) * 0.65)
    diff = obs[:, None] - centers[None, :]  # (K, B)
    weights = np.exp(-0.5 * (diff / eff_sigma) ** 2).astype(np.float32)

    # Single matmul-equivalent contraction over (K, B) -> (N, K)
    probs = np.einsum("nkb,kb->nk", hists, weights)
    log_p = np.log(np.maximum(probs, 1e-9)).sum(axis=1)

    # Soft physical out-of-support penalty: observing ink on a pure-white block strongly penalizes it.
    tol = 3.0 * eff_sigma + float(dither_bound)
    below = np.maximum(0.0, min_vals - tol - obs[None, :])
    above = np.maximum(0.0, obs[None, :] - (max_vals + tol))
    viol = below + above
    log_p -= (0.5 * (viol / eff_sigma) ** 2).sum(axis=1)
    return log_p.astype(np.float32)


def default_psf_sigmas(spec: DegradationSpec, *, auto_escalated: bool = False) -> tuple[float, float]:
    """Return default (sigma_obs, sigma_pos) for continuous_psf likelihood."""
    sigma_obs = max(0.035, (float(spec.noise_std) + 0.6 * float(spec.dither_bound)) / 255.0)
    if auto_escalated and float(spec.jitter_radius) <= 0.0:
        sigma_pos = 0.45
    else:
        sigma_pos = max(0.35, 0.5 * float(spec.jitter_radius))
    return float(sigma_obs), float(sigma_pos)


def score_continuous_psf_nll(
    obs_stack: np.ndarray,
    pred_alpha: np.ndarray,
    grad2_alpha: np.ndarray,
    *,
    sigma_obs: float = 0.04,
    sigma_pos: float = 0.45,
) -> float:
    """Anisotropic local gradient-covariance Gaussian NLL matching Rust MODEL_CONTINUOUS_PSF."""
    so = max(1e-3, float(sigma_obs))
    sp = max(0.0, float(sigma_pos))
    var0 = max(1e-6, so * so)
    sp2 = sp * sp
    obs = np.asarray(obs_stack, dtype=np.float32)
    if obs.ndim == 2:
        obs = obs[None, :, :]
    pred = np.asarray(pred_alpha, dtype=np.float32)
    g2 = np.asarray(grad2_alpha, dtype=np.float32)
    var = np.maximum(1e-6, var0 + sp2 * g2[None, :, :])
    diff = pred[None, :, :] - obs
    nll = 0.5 * ((diff * diff) / var + np.log(2.0 * math.pi * var))
    return float(np.sum(nll, dtype=np.float64))


def score_residual(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray | None = None,
    spec: DegradationSpec | None = None,
) -> ResidualMetrics:
    """Compute RMSE, MAE, max error, and optional per-block errors between pred and target."""
    p = to_luma(pred)
    t = to_luma(target)
    if p.shape != t.shape:
        im = Image.fromarray(np.clip(p, 0.0, 255.0).astype(np.uint8), mode="L")
        p = np.asarray(im.resize((t.shape[1], t.shape[0]), Image.Resampling.BILINEAR), dtype=np.float32)
    diff = p - t
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        sel = diff[m] if np.any(m) else diff.ravel()
    else:
        sel = diff.ravel()
    rmse = float(np.sqrt(np.mean(sel * sel)))
    mae = float(np.mean(np.abs(sel)))
    max_err = float(np.max(np.abs(sel)))

    block_errors: list[float] = []
    if spec is not None and spec.kind != "gaussian_blur":
        boxes = block_boxes(t.shape[0], t.shape[1], spec)
        for y0, y1, x0, x1 in boxes:
            bd = diff[y0:y1, x0:x1]
            block_errors.append(round(float(np.sqrt(np.mean(bd * bd))), 4))

    return ResidualMetrics(rmse=rmse, mae=mae, max_err=max_err, block_errors=block_errors)


def calibrate_ties(
    scores: np.ndarray,
    chars: list[str],
    *,
    margin: float = 0.0,
    min_gap: float = 0.5,
    is_log_lik: bool = False,
    top_n: int = 12,
    max_credible: int = 24,
) -> tuple[str, int, float, bool, list[str], list[SlotCandidate]]:
    """Evaluate ties, runner-up gap, and Bayesian 95% credible set for one character slot."""
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0 or len(chars) != s.size:
        raise ValueError("scores and chars must be non-empty and equal length")

    if is_log_lik:
        order = np.argsort(-s)
        best = float(s[order[0]])
        second = float(s[order[1]]) if s.size > 1 else best - 100.0
        gap = best - second
        shifted = s[order] - best
        probs = np.exp(np.clip(shifted, -80.0, 0.0))
        probs /= np.sum(probs)
        cum = np.cumsum(probs)
        k_cred = int(np.searchsorted(cum, 0.95) + 1)
        k_cred = max(1, min(k_cred, max_credible, s.size))
        credible = [chars[i] for i in order[:k_cred]]
        eff_margin = max(float(margin), 1e-4)
        tied_best = int(np.count_nonzero(s >= best - eff_margin))
        is_uncertain = (len(credible) > 1) or (float(probs[0]) < 0.80)
        top = [
            SlotCandidate(char=chars[int(order[i])], score=float(s[order[i]]), prob=float(probs[i]))
            for i in range(min(top_n, s.size))
        ]
        return chars[int(order[0])], tied_best, float(gap), is_uncertain, credible, top

    # Lower-is-better residual error mode
    order = np.argsort(s)
    best = float(s[order[0]])
    second = float(s[order[1]]) if s.size > 1 else best + 100.0
    gap = second - best
    eff_margin = max(float(margin), 0.05 * best, 1e-6)
    tied_best = int(np.count_nonzero(s <= best + eff_margin))
    credible = [chars[int(i)] for i in order[: min(tied_best, max_credible)]]
    is_uncertain = (tied_best > 1) or (gap < float(min_gap))
    top = [
        SlotCandidate(char=chars[int(order[i])], score=float(s[order[i]]))
        for i in range(min(top_n, s.size))
    ]
    return chars[int(order[0])], tied_best, float(gap), is_uncertain, credible, top


def render_diff_image(
    target: np.ndarray,
    candidates: list[tuple[str, np.ndarray, float]],
    out_path: Path,
) -> Path:
    """Render target, each candidate prediction, and red-highlighted error heatmap as one PNG."""
    t = to_luma(target)
    h, w = t.shape
    pad = 8
    label_h = 18
    row_h = h + label_h + pad
    n_rows = 1 + len(candidates)
    canvas_w = max(w * 2 + pad * 3, 280)
    canvas_h = pad + n_rows * row_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    def _gray_to_rgb(arr: np.ndarray) -> Image.Image:
        u8 = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(np.stack([u8, u8, u8], axis=-1))

    # Target row
    draw.text((pad, pad), "TARGET", fill=(230, 230, 235))
    canvas.paste(_gray_to_rgb(t), (pad, pad + label_h))

    for idx, (label, pred, score) in enumerate(candidates, start=1):
        p = to_luma(pred)
        if p.shape != t.shape:
            p = np.asarray(
                Image.fromarray(np.clip(p, 0.0, 255.0).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
        y_top = pad + idx * row_h
        safe_label = f"#{idx} {label}  score={score:.3f}"
        draw.text((pad, y_top), safe_label, fill=(210, 225, 255))
        canvas.paste(_gray_to_rgb(p), (pad, y_top + label_h))

        # Red-channel error overlay
        err = np.clip(np.abs(p - t) * 2.0, 0.0, 255.0)
        base = np.clip(t, 0.0, 255.0)
        heat = np.stack(
            [
                np.clip(base * 0.5 + err, 0.0, 255.0),
                np.clip(base * (1.0 - err / 255.0 * 0.7), 0.0, 255.0),
                np.clip(base * (1.0 - err / 255.0 * 0.7), 0.0, 255.0),
            ],
            axis=-1,
        ).astype(np.uint8)
        canvas.paste(Image.fromarray(heat), (pad * 2 + w, y_top + label_h))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path
