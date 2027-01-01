"""Recover a scalar ink observation from a two-color RGB line."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from unmosaic.kernel import prepare_blur
from unmosaic.raster import render_sprite_bank
from unmosaic.schema import BLUR_KINDS, DegradationSpec


@dataclass(frozen=True)
class InkAxis:
    background: np.ndarray
    direction: np.ndarray
    extent: float
    peak: float

    def ink_rgb(self, contrast: float) -> list[int]:
        return (self.background + contrast * self.direction).round().clip(0, 255).astype(int).tolist()

    def distance(self, image: np.ndarray) -> np.ndarray:
        return (image[..., :3].astype(np.float32) - self.background) @ self.direction

    def project(self, image: np.ndarray, contrast: float) -> np.ndarray:
        return np.clip(255. - (255. / contrast) * self.distance(image), 0., 255.).astype(np.float32)


def ink_axis(image: np.ndarray) -> InkAxis | None:
    """Fit the line from the dominant background into the RGB cube.

    Reject textured and multicolor patches. A near-zero luminance difference
    is not evidence of a blank line when the chromatic direction is strong.
    """
    if image.ndim != 3 or image.shape[2] < 3 or min(image.shape[:2]) < 6:
        return None
    sy, sx = max(1, image.shape[0] // 192), max(1, image.shape[1] // 512)
    pixels = image[::sy, ::sx, :3].reshape(-1, 3).astype(np.float32)
    bg = np.median(pixels, axis=0)
    # The outside of a chat bubble and its fill are two backgrounds.
    # Segment those regions before trying to estimate an ink color.
    border = np.concatenate((image[0, :, :3], image[-1, :, :3], image[:, 0, :3], image[:, -1, :3]))
    if np.max(np.abs(np.median(border, axis=0) - bg)) > 12.:
        return None
    delta = pixels - bg
    norm = np.max(np.abs(delta), axis=1)
    peak = float(np.percentile(norm, 99.8))
    if peak < 5 or np.mean(norm < max(3., peak * .06)) < .35:
        return None
    if np.mean(norm > .32 * peak) > .40:
        return None
    ink = delta[norm > max(3., .32 * peak)]
    if len(ink) < 6:
        return None
    vec = np.mean(ink, axis=0)
    length = np.linalg.norm(vec)
    if length < .22 * peak:
        return None
    axis = vec / length
    residual = ink - (ink @ axis)[:, None] * axis
    if np.mean(residual ** 2) > max(2.5 ** 2, .015 * np.mean(ink ** 2)):
        return None
    # Retain the existing neutral high-contrast and tinted-bubble calibration.
    if np.ptp(bg) < 5 and np.ptp(vec) < 3 and (bg.mean() < 45 or bg.mean() > 218) and peak >= 33:
        return None
    if np.ptp(bg) > 40 and np.max(np.abs(bg - bg.mean())) > 20:
        cb, cv = bg - bg.mean(), axis - axis.mean()
        endpoint = bg - float(cb @ cv) / max(1e-6, float(cv @ cv)) * axis
        if np.ptp(endpoint) < 25 and (-25 <= endpoint.mean() <= 45 or 210 <= endpoint.mean() <= 280):
            return None
    extent = float(np.min(np.where(axis >= 0, 255. - bg, bg) / np.maximum(np.abs(axis), 1e-6)))
    signal = delta @ axis
    high = float(np.percentile(signal, 99.9))
    if high < 5 or extent < high * .8:
        return None
    return InkAxis(bg, axis, max(extent, high), high)


def estimate_contrast(axis: InkAxis, rgb: np.ndarray, spec: DegradationSpec, font: Path,
                      size: int | None, chinese: bool) -> float:
    """Match the scale-free shape of representative glyphs to observed ink.

    Blurred pixels rarely contain solid ink. The second-to-first moment ratio
    scales linearly with foreground contrast, independently of the padding.
    """
    if spec.kind not in (*BLUR_KINDS, 'mean_srgb', 'jittered_mean'):
        return axis.peak
    ink = axis.distance(rgb)
    values = ink[ink > max(1., axis.peak * .035)]
    if not values.size:
        return axis.extent
    if not size:
        active = np.flatnonzero(np.max(ink, axis=1) > .25 * axis.peak)
        height = int(np.ptp(active)) + 1 if active.size else 20
        # A block row extends beyond the actual ink on both sides.
        if spec.kind == 'mean_srgb':
            height = max(10., height - .55 * spec.block_y)
        size = max(10, min(80, round(height * (1.0 if chinese else 1.25))))
    chars = ('的一是了我不在人有他这为之来大中个上们到说国和地也子时道出而要于就下得可你年生自'
             if chinese else 'etaoinshrdlucmfwypvbgkqjxz')
    if spec.kind in BLUR_KINDS:
        _, kernel, _ = prepare_blur([ink], spec)
        options = dict(blur_kernel=kernel)
    else:
        options = dict(box_mean=(round(spec.block_y), round(spec.block_x)))
    bank = render_sprite_bank(font, size, chars, **options)[0]
    ref = float(np.sum(bank * bank) / max(1., float(bank.sum())))
    observed = float(np.sum(values * values) / values.sum())
    return float(np.clip(observed / max(.02, ref), axis.peak, axis.extent))
