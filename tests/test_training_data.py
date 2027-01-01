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


def test_mix_plan_matches_line_synthesis_modes():
    mix, block_prob = glyph_data.sample_mix_plan(60000, device=torch.device("cpu"), generator=torch.Generator().manual_seed(11))
    share = (1.0 - glyph_data.BLEND_SHARE) / 3.0
    assert float((mix == 1.0).float().mean()) == pytest.approx(share, abs=0.01)
    assert float((mix == 0.0).float().mean()) == pytest.approx(share, abs=0.01)
    blockwise = block_prob >= 0
    assert float(blockwise.float().mean()) == pytest.approx(share, abs=0.01)
    blend = ~blockwise & (mix > 0.0) & (mix < 1.0)
    assert float(blend.float().mean()) == pytest.approx(glyph_data.BLEND_SHARE, abs=0.01)
    assert torch.equal(block_prob[blockwise], torch.full_like(block_prob[blockwise], glyph_data.MIXED_SNAP_CHANCE))
    assert float(block_prob[~blockwise].max()) < 0.0, "non-mixed lines must keep the single blend weight"
    legacy = glyph_data.sample_mix(4096, device=torch.device("cpu"), generator=torch.Generator().manual_seed(2))
    assert tuple(legacy.shape) == (4096,) and float(legacy.min()) >= 0.0 and float(legacy.max()) <= 1.0


def test_sample_widths_follow_glyph_strength_band():
    widths = glyph_data.sample_widths(40000, device=torch.device("cpu"), generator=torch.Generator().manual_seed(13))
    low, high = glyph_data.WIDTH_RANGE
    assert int(widths.min()) == low and int(widths.max()) == high
    assert int((widths < 3).float().sum()) > 0, "light strengths must reach the narrowest blocks"
    assert int((widths > 7).float().sum()) > 0, "heavy strengths must reach the widest blocks"


def test_aligned_phase_puts_grid_pad_pixels_above_the_crop():
    widths = torch.full((6000,), 6)
    torch.manual_seed(19)
    phase_y, phase_x = glyph_data.sample_phase(6000, widths, device=torch.device("cpu"), generator=torch.Generator().manual_seed(19))
    assert float((phase_y < widths).float().mean()) == 1.0 and float((phase_x < widths).float().mean()) == 1.0
    residues = (phase_y % widths)
    assert int(residues.unique().numel()) > 1, "vertical phase must cover several grid offsets"
    assert int((phase_y == 0).float().sum()) > 0

    pad, size = glyph_data.PAD, glyph_data.IMAGE_SIZE
    for pad_px in range(4):
        phase = pad_px % 6
        groups = _groups(6, phase, 0)
        top = min(key[0] for key in groups)
        assert top == pad - pad_px, "aligned phase must place the grid pad px above the crop top"


def test_phase_y_keeps_a_random_share():
    widths = torch.full((20000,), 7)
    generator = torch.Generator().manual_seed(29)
    phase_y, _ = glyph_data.sample_phase(20000, widths, device=torch.device("cpu"), generator=generator)
    aligned_residues = {pad % 7 for pad in range(4)}
    free = ~torch.isin(phase_y, torch.tensor(sorted(aligned_residues)))
    expected = (1.0 - glyph_data.PHASE_Y_ALIGNED_SHARE) * (7 - len(aligned_residues)) / 7
    assert float(free.float().mean()) == pytest.approx(expected, abs=0.01)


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


def _native_groups(side, width, phase_y, phase_x):
    pad = glyph_data.PAD
    span = side + 2 * pad
    groups = {}
    for row in range(side):
        for col in range(side):
            y0 = min(max(((row + phase_y) // width) * width - phase_y + pad, 0), span - width)
            x0 = min(max(((col + phase_x) // width) * width - phase_x + pad, 0), span - width)
            groups.setdefault((y0, x0), []).append((row, col))
    return groups


def test_native_banks_keep_their_own_side():
    charset = build_charset(200)
    sampler = glyph_data.GlyphSampler(
        charset, torch.device("cpu"), seed=41, native_sizes=(24, 44), legacy_share=0.0
    )
    assert sorted(sampler._native_banks) == [24, 44]
    for size in (24, 44):
        bank, valid = sampler._native_banks[size]
        assert tuple(bank.shape) == (len(sampler.fonts), len(charset), 1, size, size)
        labels = torch.arange(8)
        picked = sampler._pick_native(labels, size)
        assert tuple(picked.shape) == (8, 1, size, size)
        assert float(picked.min()) >= 0.0 and float(picked.max()) <= 1.0


def test_native_batch_covers_both_extreme_sizes():
    charset = build_charset(200)
    sampler = glyph_data.GlyphSampler(
        charset, torch.device("cpu"), seed=43, native_sizes=(24, 44), legacy_share=0.0
    )
    images, labels = sampler.batch(96)
    check_batch(images, labels, 96, len(charset))
    assert tuple(images.shape) == (96, 1, glyph_data.IMAGE_SIZE, glyph_data.IMAGE_SIZE)
    assert float(images.max()) > 0.0
    assert sampler.describe()["mosaic_order"].startswith("native-size mosaic")


def test_native_edge_pollution_uses_neighbour_of_same_side():
    charset = build_charset(200)
    sampler = glyph_data.GlyphSampler(
        charset, torch.device("cpu"), seed=47, native_sizes=(24, 44), legacy_share=0.0
    )
    for size in (24, 44):
        images = torch.zeros(256, 1, size, size)
        out = sampler._pollute_edges(
            images, scale=size / glyph_data.IMAGE_SIZE, picker=lambda lb, s=size: sampler._pick_native(lb, s)
        )
        assert tuple(out.shape) == (256, 1, size, size), "neighbour must match the native frame side"
        assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
        assert float(out[:, :, :, 0].amax()) > 0.0 or float(out[:, :, :, -1].amax()) > 0.0


def test_mosaic_keeps_a_non_32_frame_side():
    side = 36
    torch.manual_seed(53)
    images = torch.zeros(2, 1, side, side)
    images[:, :, 4:32, 4:32] = torch.rand(1, 1, 28, 28)
    out = glyph_data.mosaic(
        images,
        torch.tensor([6, 5]),
        torch.tensor([0, 1]),
        torch.tensor([2, 3]),
        torch.tensor([0, 0]),
        torch.tensor([0, 0]),
        torch.tensor([1.0, 0.0]),
    )
    assert tuple(out.shape) == (2, 1, side, side)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    groups = _native_groups(side, 6, 0, 2)
    for cells in groups.values():
        values = {float(out[0, 0, row, col]) for row, col in cells}
        assert len(values) == 1, "a snapped block at the native side must stay constant"
