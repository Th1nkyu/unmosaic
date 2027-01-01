"""Fit one contrast and subpixel translation to a complete box-averaged line."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, NamedTuple

import numpy as np

from unmosaic.native import line_batch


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

    def transform_rows(self, sprites: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Evaluate only the rows sampled by a CJK line, including zero padding."""
        height = sprites.shape[1]
        valid = (rows >= 0) & (rows < height)
        # Pack the required source neighbor next to each output row. Both
        # horizontal interpolation and gain precede the vertical interpolation.
        source = np.concatenate((rows, rows - int(np.sign(self.dy)))) if self.dy else rows
        packed = MeanFit(self.gain, self.dx).transform(sprites[:, source.clip(0, height - 1)])
        out = packed[:, :rows.size]
        if self.dy:
            neighbor = source[rows.size:]
            border = (neighbor < 0) | (neighbor >= height)
            weight = np.float32(abs(self.dy))
            out[:, ~border] += weight * (packed[:, rows.size:][:, ~border] - out[:, ~border])
            out[:, border] *= 1.0 - weight
        out[:, ~valid] = 0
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
    result = line_batch(obs, [ids], sprites, advances, xs, ys, fit=True)
    if result is None:
        return _fit_reference(obs, ids, sprites, advances, xs, ys)
    gain, dx, dy, sse, robust = result[0].tolist()
    return MeanFit(gain, dx, dy), sse, robust


def _fit_reference(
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


SpriteBank = tuple[np.ndarray, np.ndarray, np.ndarray | None, int, int, int, int]
_MEAN_ACCEPT_RATIO = 0.85


class MeanCandidate(NamedTuple):
    config: dict[str, Any]
    bank: SpriteBank
    fit: MeanFit
    sx: int
    br: int
    sse: float
    text: str
    cost: float


class MeanSearch:
    """Compare sentences across fonts at one error scale, using all observed frames."""
    def __init__(self, obs: np.ndarray, initial_sse: float, charset: str):
        self.obs, self.charset = obs, charset
        self.cutoff = _MEAN_ACCEPT_RATIO * initial_sse
        # Estimate the floor from the blank halo. On clean data even a small
        # residual can distinguish two nearly identical words.
        halo = np.concatenate((obs[:, (0, -1), :].ravel(), obs[:, 1:-1, (0, -1)].ravel()))
        faint = halo[halo <= 3 / 255]
        noise = np.sqrt(np.mean(faint ** 2)) if faint.size >= 8 else 0.0
        self.stop_sse = obs.size * min(0.85 / 255, max(0.0015, 1.8 * noise)) ** 2
        self.by_font: dict[str, MeanCandidate] = {}
        self.seen = set()
        self.best: MeanCandidate | None = None

    def consider(self, cfg: dict[str, Any], bank: SpriteBank, sx: int, br: int, ids: list[int],
                 penalty: Callable[[str], float], *, advance: float | None = None, length_cost: float = 0.0) -> None:
        self.consider_batch(cfg, bank, sx, br, [ids], penalty, advance=advance, length_cost=length_cost)

    def consider_batch(self, cfg: dict[str, Any], bank: SpriteBank, sx: int, br: int, sequences: list[list[int]],
                       penalty: Callable[[str], float], *, advance: float | None = None, length_cost: float = 0.0) -> None:
        font, grid = str(cfg["font_path"]), cfg["native_grid"]
        fresh = []
        for ids in sequences:
            key = (font, cfg["size"], cfg["no_hint"], id(grid), sx, br, advance, tuple(ids))
            if key not in self.seen:
                self.seen.add(key)
                fresh.append(ids)
        if not fresh:
            return
        sp, adv, _, _, _, by, xp = bank
        if advance is not None:
            adv = np.full_like(adv, advance)
        xs, ys = grid.xs_rel + xp + sx, grid.ys_rel + by - br
        result = line_batch(self.obs, fresh, sp, adv, xs, ys, fit=True)
        for i, ids in enumerate(fresh):
            if result is None:
                fit, sse, robust = _fit_reference(self.obs, ids, sp, adv, xs, ys)
            else:
                gain, dx, dy, sse, robust = result[i].tolist()
                fit = MeanFit(gain, dx, dy)
            if sse + length_cost >= self.cutoff:
                continue
            text = "".join(self.charset[j] for j in ids)
            cost = robust + penalty(text) + length_cost
            if font not in self.by_font or cost < self.by_font[font].cost:
                proposal = MeanCandidate(cfg, bank, fit, sx, br, sse, text, cost)
                self.by_font[font] = proposal
                if self.best is None or cost < self.best.cost:
                    self.best = proposal

    def at_noise_floor(self) -> bool:
        return self.best is not None and self.best.sse <= self.stop_sse

    def alternatives(self) -> list[dict[str, Any]]:
        return [dict(font=Path(c.config["font_path"]).name, size=c.config["size"], text=c.text,
                     rmse=round(255 * math.sqrt(c.sse / self.obs.size), 4), cost=c.cost)
                for c in sorted(self.by_font.values(), key=lambda c: c.cost)]
