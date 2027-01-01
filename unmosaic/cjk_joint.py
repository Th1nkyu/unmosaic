"""Single-frame CJK decoding with random block sampling and aligned glyph logits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from unmosaic.block_likelihood import block_nll
from unmosaic.cjk_topk import predict_line
from unmosaic.grid import NativeGrid
from unmosaic.schema import DegradationSpec


@dataclass
class JointFit:
    physical: np.ndarray
    penalty: np.ndarray
    outside: float
    sx: int
    baseline: int
    no_hint: bool
    evidence: dict
    diagnostics: dict

    def candidates(self, paths: list[tuple[float, str]], charset: str) -> tuple[list[dict], str]:
        """Recompute separate costs, always including the pure physical path."""
        ids = {ch: i for i, ch in enumerate(charset)}
        pure = ''.join(charset[i] for i in self.physical.argmin(axis=1))
        texts = dict.fromkeys(text for _, text in paths)
        texts[pure] = None
        result = []
        for text in texts:
            index = np.arange(len(text)), [ids[ch] for ch in text]
            result.append(dict(text=text, phys_cost=self.outside + float(self.physical[index].sum(dtype=np.float64)),
                               visual_cost=float(self.penalty[index].sum(dtype=np.float64))))
        return result, pure


def _logit_costs(evidence: dict, charset: str) -> np.ndarray:
    """Bound the network's influence. Missing classes receive a typical cost."""
    logits = evidence['logits']
    indices = {ch: i for i, ch in enumerate(evidence['charset'])}
    ids = np.array([indices.get(ch, -1) for ch in charset])
    delta = logits.max(axis=1, keepdims=True) - logits[:, ids]
    delta[:, ids < 0] = np.median(delta[:, ids >= 0], axis=1, keepdims=True)
    delta[[not slot for slot in evidence['slots']]] = 0
    # Both sources describe the same pixels. Treat logits as a tempered prior,
    # never as another independent observation of the entire line.
    return 0.35 * np.minimum(delta, 10.0)


def _observation_sigma(obs: np.ndarray, spec: DegradationSpec, count: int) -> float:
    """Combine declared noise with the spread of almost-blank blocks.

    Ink clips at zero on paper. For centred Gaussian noise clipped there,
    the 84th percentile still estimates one standard deviation. Exclude
    strokes and require enough background before using the estimate.
    """
    levels = obs[(obs > 0.01) & (obs < 0.99)] * 255
    quantized = levels.size >= count and np.all(np.abs(levels - np.rint(levels)) < 1e-3)
    declared = (spec.noise_std + spec.dither_bound * 0.6) / max(1, abs(spec.fg - spec.bg))
    paper = obs[obs < 6 / 255]
    inferred = float(np.percentile(paper, 84)) if paper.size >= 24 else 0.0
    return max(0.45 / 255 if quantized else 0.009, declared, inferred)


def fit_joint(model_path: Path | str, spec: DegradationSpec, grid: NativeGrid, *,
              banks: dict[bool, np.ndarray], base_y: int, x_pad: int, size: int,
              advance: float, sx: int, baseline: int, charset: str,
              coarse: np.ndarray, evidence: dict) -> JointFit | None:
    """Refine one shared origin on a small pool, then score the entire alphabet.

    Grid coordinates are relative to the first active sample. Reconstructing the
    observed tiles from that same grid avoids guessing the crop's absolute origin
    or applying a second foreground/background estimate to coloured text.
    """
    count = len(coarse)
    bw, bh = round(spec.block_x), round(spec.block_y)
    if (len(grid.obs_alphas) != 1 or grid.is_alternating or spec.kind != 'stochastic_point'
            or not 1 <= count <= 512 or not 2 <= min(bw, bh) <= max(bw, bh) <= 64
            or abs(spec.block_x - bw) > 1e-6 or abs(spec.block_y - bh) > 1e-6
            or not np.all(np.diff(grid.xs_rel) == bw) or not np.all(np.diff(grid.ys_rel) == bh)
            or size / max(bw, bh) < 2.5 or abs(advance - size) > 0.1 * size):
        return None
    obs = grid.obs_alphas[0]
    if not obs.size or np.count_nonzero(obs > 0.06) < count or obs.size * bw * bh > 16_000_000:
        return None
    left = grid.xs_rel - int(spec.sample_dx * bw)
    top = grid.ys_rel - int(spec.sample_dy * bh)
    image = obs.repeat(bh, axis=0).repeat(bw, axis=1)

    def aligned(x: int, y: int) -> dict:
        result = {}
        predict_line(model_path, image, x=-x - int(left[0]), baseline=y - int(top[0]),
                     size=size, advance=advance, count=count, _evidence=result)
        return result

    if 'logits' not in evidence or len(evidence['slots']) != count:
        evidence = aligned(sx, baseline)
    if not set(charset).intersection(evidence['charset']) or not any(evidence['slots']):
        return None
    idx = {ch: i for i, ch in enumerate(charset)}
    # Only the placement search is pruned. The physical optimum and confidence
    # below are computed over every glyph, including those outside model Top-K.
    pool = [np.unique(np.array([*np.argsort(row, kind='stable')[:16],
                                *(idx[ch] for ch in slot[:32] if ch in idx)], dtype=np.int32))
            for row, slot in zip(coarse, evidence['slots'])]
    # On lossless 8-bit levels, a fractional edge can distinguish otherwise
    # identical blocks. Keep wider kernels for uncertain contrast and noise.
    sigma = _observation_sigma(obs, spec, count)
    floor = 0.0001 if sigma < 0.004 else 0.0005
    bg = -np.log(floor + (1 - floor) * np.exp(-0.5 * (obs / sigma) ** 2)).sum(axis=0)
    pens = np.rint(np.arange(count + 1) * advance).astype(np.int32)
    centers = left + bw // 2
    all_ids = np.arange(len(charset), dtype=np.int32)

    def score(bank: np.ndarray, x: int, y: int, *, full: bool = False):
        edges = np.searchsorted(centers, pens - x)
        outside = float(bg[:edges[0]].sum() + bg[edges[-1]:].sum())
        rows = []
        for i, (start, end) in enumerate(zip(edges, edges[1:])):
            ids = all_ids if full else pool[i]
            xx = left[start:end] + (x + x_pad - pens[i])
            yy = top + (base_y - y)
            rows.append(block_nll(bank, ids, obs[:, start:end].ravel(),
                                  np.tile(xx, len(yy)), np.repeat(yy, len(xx)), bw, bh,
                                  sigma=sigma, mean_weight=0.28, outlier=floor))
        return rows, outside

    radius = min(4, max(bw, bh) // 2)
    offsets = sorted(((dx, dy) for dx in range(-radius, radius + 1)
                      for dy in range(-radius, radius + 1)), key=lambda p: p[0] ** 2 + p[1] ** 2)
    best = float('inf')
    winner = None
    for hint, bank in banks.items():
        for dx, dy in offsets:
            costs, outside = score(bank, sx + dx, baseline + dy)
            cost = outside + sum(float(row.min()) for row in costs)
            if cost < best:
                winner, best = (hint, sx + dx, baseline + dy), cost
    if winner is None:
        return None
    hint, x, y = winner
    aligned_evidence = aligned(x, y)
    if not any(aligned_evidence['slots']):
        return None
    physical, outside = score(banks[hint], x, y, full=True)
    penalty = _logit_costs(aligned_evidence, charset)
    info = dict(dx=x - sx, dy=y - baseline, sigma=float(sigma), mean_weight=0.28,
                layouts=len(offsets) * len(banks), classes=len(charset))
    return JointFit(np.stack(physical), penalty, outside, x, y, hint, aligned_evidence, info)
