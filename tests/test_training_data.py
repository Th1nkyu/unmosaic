"""Tests for the v6 single-glyph sampler."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
F = pytest.importorskip("torch.nn.functional")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training import data as glyph_data  # noqa: E402
from training.train import build_charset, check_batch  # noqa: E402


def _groups(width, phase_y, phase_x, shift_y=0, shift_x=0):
    size, pad = glyph_data.IMAGE_SIZE, glyph_data.PAD
    span = size + 2 * pad
    groups = {}
    for row in range(size):
        for col in range(size):
            y0 = min(max(((row + phase_y) // width) * width - phase_y + pad + shift_y, 0), span - width)
            x0 = min(max(((col + phase_x) // width) * width - phase_x + pad + shift_x, 0), span - width)
            groups.setdefault((y0, x0), []).append((row, col))
    return groups


def _interior(groups, width):
    pad, size = glyph_data.PAD, glyph_data.IMAGE_SIZE
    return {key: cells for key, cells in groups.items() if key[0] >= pad and key[1] >= pad and key[0] + width <= pad + size and key[1] + width <= pad + size}


def test_point_mosaic_shares_one_point_per_block():
    width = 10
    images = (torch.arange(1024, dtype=torch.float32).reshape(1, 1, 32, 32) / 2048.0 + 0.25)
    out = glyph_data.mosaic(
        images,
        torch.tensor([width]),
        torch.tensor([0]),
        torch.tensor([0]),
        torch.tensor([0]),
        torch.tensor([0]),
        torch.tensor([1.0]),
    )
    assert tuple(out.shape) == (1, 1, glyph_data.IMAGE_SIZE, glyph_data.IMAGE_SIZE)
    view = out[0, 0]
    padded = F.pad(images, (glyph_data.PAD,) * 4, value=0.0)[0, 0]

    groups = _interior(_groups(width, 0, 0), width)
    assert len(groups) >= 4

    offsets = set()
    for (y0, x0), cells in groups.items():
        values = {float(view[row, col]) for row, col in cells}
        assert len(values) == 1, "one block must share a single sampled point"
        value = values.pop()
        hits = [
            (row - y0, col - x0)
            for row in range(y0, y0 + width)
            for col in range(x0, x0 + width)
            if float(padded[row, col]) == value
        ]
        assert len(hits) == 1, "block value must come from exactly one in-block pixel"
        offsets.add(hits[0])
    assert len(offsets) > 1, "all blocks picked the same in-block point"


def test_mixed_width_phase_and_batch_dimensions():
    torch.manual_seed(3)
    batch = 6
    images = torch.rand(batch, 1, glyph_data.IMAGE_SIZE, glyph_data.IMAGE_SIZE)
    widths = torch.tensor([3, 4, 5, 6, 8, 10])
    phase_y = torch.tensor([0, 1, 2, 3, 0, 4])
    phase_x = torch.tensor([1, 0, 3, 2, 4, 1])
    shift_y = torch.tensor([0, 1, -1, 0, 2, -2])
    shift_x = torch.tensor([-1, 0, 1, -1, 0, 2])
    mix = torch.tensor([1.0, 0.0, 1.0, 0.5, 1.0, 0.0])
    out = glyph_data.mosaic(images, widths, phase_y, phase_x, shift_y, shift_x, mix)

    assert tuple(out.shape) == (batch, 1, glyph_data.IMAGE_SIZE, glyph_data.IMAGE_SIZE)
    assert out.dtype == torch.float32
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0

    for index in range(batch):
        groups = _groups(
            int(widths[index]),
            int(phase_y[index]),
            int(phase_x[index]),
            int(shift_y[index]),
            int(shift_x[index]),
        )
        for cells in groups.values():
            values = {float(out[index, 0, row, col]) for row, col in cells}
            assert len(values) == 1, f"sample {index} block must be constant"
        assert float(out[index].max()) > 0.0


def test_sampler_contract_on_cpu():
    charset = build_charset(3500)
    sampler = glyph_data.GlyphSampler(charset, torch.device("cpu"), seed=17)
    images, labels = sampler.batch(8)
    check_batch(images, labels, 8, len(charset))
    again, _ = sampler.batch(8)
    assert not torch.equal(images, again)


def test_fonts_skip_held_out_files():
    charset = build_charset(3500)
    sampler = glyph_data.GlyphSampler(charset, torch.device("cpu"), seed=3)
    assert sampler.fonts
    names = [path.name.lower() for path in sampler.fonts]
    for blocked in glyph_data.EXCLUDED_FONT_NAMES:
        assert all(blocked not in name for name in names)
    assert all(path.is_file() for path in sampler.fonts)


def test_mix_plan_keeps_fixed_pure_modes():
    mix, block_prob = glyph_data.sample_mix_plan(40000, device=torch.device("cpu"), generator=torch.Generator().manual_seed(11))
    assert float((mix == 1.0).float().mean()) == pytest.approx(0.2, abs=0.01)
    assert float((mix == 0.0).float().mean()) == pytest.approx(0.3, abs=0.01)
    blockwise = block_prob >= 0
    assert float(blockwise.float().mean()) == pytest.approx(0.3, abs=0.01)
    blend = ~blockwise & (mix > 0.0) & (mix < 1.0)
    assert float(blend.float().mean()) == pytest.approx(0.2, abs=0.01)
    chance = block_prob[blockwise]
    assert float(chance.min()) >= 0.1 and float(chance.max()) <= 0.9
    assert float(chance.std()) > 0.1, "per-block snap chance must vary per sample"
    legacy = glyph_data.sample_mix(4096, device=torch.device("cpu"), generator=torch.Generator().manual_seed(2))
    assert tuple(legacy.shape) == (4096,) and float(legacy.min()) >= 0.0 and float(legacy.max()) <= 1.0


def test_blockwise_snap_is_constant_per_block():
    torch.manual_seed(5)
    images = torch.rand(2, 1, glyph_data.IMAGE_SIZE, glyph_data.IMAGE_SIZE)
    geometry = (torch.tensor([6, 4]), torch.tensor([1, 2]), torch.tensor([0, 3]), torch.tensor([0, 1]), torch.tensor([1, -1]))

    def run(mix, block_prob=None):
        torch.manual_seed(7)
        return glyph_data.mosaic(images, *geometry, mix, block_prob=block_prob)

    point = run(torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0]))
    mean = run(torch.tensor([0.0, 0.0]))
    mixed = run(torch.tensor([0.0, 0.0]), torch.tensor([0.0, 1.0]))
    assert torch.equal(mixed[0], mean[0]), "block chance 0 must stay at the block mean"
    assert torch.equal(mixed[1], point[1]), "block chance 1 must snap every block to one point"
    assert not torch.allclose(point[1], mean[1])
    groups = _groups(int(geometry[0][1]), int(geometry[1][1]), int(geometry[2][1]), int(geometry[3][1]), int(geometry[4][1]))
    for cells in groups.values():
        values = {float(mixed[1, 0, row, col]) for row, col in cells}
        assert len(values) == 1, "a snapped block must stay constant"


def test_neighbor_overlay_touches_side_bands_only():
    size = glyph_data.IMAGE_SIZE
    images = torch.zeros(2, 1, size, size)
    others = torch.arange(size, dtype=torch.float32).reshape(1, 1, 1, -1).expand(2, 1, size, size).contiguous() + 1.0
    out = glyph_data._paste_neighbors(
        images, others, torch.tensor([True, True]), torch.tensor([True, False]), torch.tensor([2, 3])
    )
    assert torch.equal(out[0, :, :, :2], others[0, :, :, size - 2 :])
    assert torch.equal(out[1, :, :, size - 3 :], others[1, :, :, :3])
    assert float(out[:, :, :, 2 : size - 3].abs().sum()) == 0.0, "neighbour ink must stay in the side bands"
    assert torch.equal(out[:, :, 0], out[:, :, -1]), "rows must not be shifted vertically"


def test_sampler_batch_pollutes_side_bands():
    charset = build_charset(400)
    sampler = glyph_data.GlyphSampler(charset, torch.device("cpu"), seed=23)
    images, _ = sampler.batch(512)
    left = images[:, :, :, 0].amax(dim=(1, 2))
    right = images[:, :, :, glyph_data.IMAGE_SIZE - 1].amax(dim=(1, 2))
    assert bool((left > 0).any()) and bool((right > 0).any()), "neighbour glyphs must reach the outer columns"
