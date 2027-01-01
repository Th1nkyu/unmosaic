"""Fit one contrast and subpixel translation to a complete box-averaged line."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MeanFit:
    gain: float = 1.0
    dx: float = 0.0
    dy: float = 0.0

    def transform(self, sprites: np.ndarray) -> np.ndarray:
        """Translate the ink, using zero outside the sprite. Leave cached data intact."""
        out = sprites * np.float32(self.gain)
        for shift, axis in ((self.dx, 2), (self.dy, 1)):
            if shift:
                plane = np.moveaxis(out, axis, -1)
                if shift < 0:
                    plane = plane[..., ::-1]
                weight = np.float32(abs(shift))
                plane[..., 1:] += weight * (plane[..., :-1] - plane[..., 1:])
                plane[..., 0] *= 1.0 - weight
        return out


def _line_samples(
    ids: list[int], sprites: np.ndarray, advances: np.ndarray, xs: np.ndarray, ys: np.ndarray,
) -> np.ndarray:
    """Predict the line at the grid and its eight one-pixel neighbors."""
    _, height, width = sprites.shape
    chars = np.asarray(ids, dtype=np.intp)
    pen = np.rint(np.cumsum(advances[chars], dtype=np.float64) - advances[chars]).astype(np.int32)
    x = xs[None, :] - pen[:, None]
    # Only gather glyphs touching a grid column. Avoid a quadratic line canvas.
    ci, col = np.nonzero((x >= -1) & (x <= width))
    xi = x[ci, col]
    out = np.zeros((3, 3, len(ys), len(xs)), dtype=np.float64)
    for dy in (-1, 0, 1):
        y = ys - dy
        rows = np.flatnonzero((y >= 0) & (y < height))
        for dx in (-1, 0, 1):
            keep = (xi - dx >= 0) & (xi - dx < width)
            values = sprites[chars[ci[keep]], y[rows, None], xi[keep] - dx]
            np.add.at(out[dy + 1, dx + 1], (rows[:, None], col[keep]), values)
    return out.reshape(3, 3, -1)


def fit_mean_line(
    obs: np.ndarray, ids: list[int], sprites: np.ndarray, advances: np.ndarray,
    xs: np.ndarray, ys: np.ndarray,
) -> tuple[MeanFit, float, float]:
    """Return the fit, total SSE and a screening loss robust to one damaged cell.

    Uniform translation commutes with box averaging. The four neighboring
    samples give an exact bilinear prediction for each quadrant. A common
    transform for the entire line prevents independent per-character warping.
    """
    samples = _line_samples(ids, sprites, advances, xs, ys)
    frames = obs.reshape(len(obs), -1).astype(np.float64)
    target = frames.mean(axis=0)
    center = samples[1, 1]

    def loss(prediction: np.ndarray) -> tuple[float, float]:
        squared = (frames - np.clip(prediction, 0, 1)) ** 2
        sse = float(squared.sum())
        # Cap only an isolated outlier. Always use the full SSE for acceptance.
        peak = float(squared.max())
        floor = max(0.012 ** 2, 16 * (sse - peak) / max(1, squared.size - 1))
        return sse, sse - max(0.0, peak - floor)

    best = MeanFit(), *loss(center)
    if np.count_nonzero(center > 0.04) < 6:
        return best
    # Start with centered derivatives, then differentiate the actual bilinear
    # surface. Downweight isolated corrupt blocks only during estimation.
    gain, dx, dy = 1.0, 0.0, 0.0
    pred = center
    gx, gy = (samples[1, 2] - samples[1, 0]) / 2, (samples[2, 1] - samples[0, 1]) / 2
    for _ in range(5):
        residual = target - gain * pred
        weights = np.sqrt(np.minimum(1.0, 0.012 / np.maximum(np.abs(residual), 1e-9)))
        jac = np.column_stack((pred, gain * gx, gain * gy))
        delta, _, rank, _ = np.linalg.lstsq(jac * weights[:, None], residual * weights, rcond=1e-5)
        if rank < 3:
            break
        gain = min(1.12, max(0.80, gain + float(delta[0])))
        dx = min(0.95, max(-0.95, dx + float(delta[1])))
        dy = min(0.95, max(-0.95, dy + float(delta[2])))
        sx, sy = (1 if dx >= 0 else -1), (1 if dy >= 0 else -1)
        ax, ay = samples[1, 1 + sx] - center, samples[1 + sy, 1] - center
        cross = samples[1 + sy, 1 + sx] - center - ax - ay
        pred = center + abs(dx) * ax + abs(dy) * ay + abs(dx * dy) * cross
        gx, gy = sx * (ax + abs(dy) * cross), sy * (ay + abs(dx) * cross)
        sse, robust = loss(gain * pred)
        if robust < best[2]:
            best = MeanFit(gain, dx, dy), sse, robust
        if np.max(np.abs(delta)) < 1e-5:
            break
    return best
