"""Independent checks of grid phase, cross-font scoring and bilingual decoding."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from unmosaic.bench import run_bilingual_benchmark
from unmosaic.detect import probe_region_degradation
from unmosaic.grid import edge_phase, resolve_grid_phase
from unmosaic.lattice import refine_render_params
from unmosaic.mean_fit import MeanSearch
from unmosaic.paths import resolve_font
from unmosaic.native import MODEL_EXACT, cjk_slot_batch
from unmosaic.schema import DegradationSpec


@pytest.mark.parametrize("b,left,top", [(6, 3, 5), (7, 6, 2), (8, 2, 6), (9, 5, 4)])
def test_cropped_grid_infers_both_axes_and_leaves_caller_unchanged(b, left, top):
    rng = np.random.default_rng(137)
    cells = rng.integers(140, 251, (7, 21), dtype=np.uint8)
    img = cells.repeat(b, 0).repeat(b, 1)[top:, left:]
    detected = probe_region_degradation(img)
    assert (detected.block_x, detected.block_y, detected.offset_x, detected.offset_y) == (b, b, b-left, b-top)
    spec = DegradationSpec(kind="mean_srgb", block_x=b, block_y=b)
    out, aligned = resolve_grid_phase([img, img], spec)
    assert aligned and (out.offset_x, out.offset_y) == (b-left, b-top)
    assert (spec.offset_x, spec.offset_y) == (0, 0)
    spec.offset_y = 0.75
    out, aligned = resolve_grid_phase([img], spec)
    assert not aligned and out.offset_y == 0.75


def test_phase_requires_repeated_edges_and_resists_isolated_border():
    profile = np.zeros(95)
    profile[2] = 100
    assert edge_phase(profile, 8)[1] == 0
    profile[4::8] = 12
    assert edge_phase(profile, 8)[0] == 5
    img = np.full((32, 48), 255, dtype=np.float32)
    spec = DegradationSpec(block_x=7.25, block_y=7.25)
    out, aligned = resolve_grid_phase([img], spec)
    assert out == spec and not aligned


def test_font_search_deduplicates_paths_and_compares_the_original_observations():
    grid = SimpleNamespace(xs_rel=np.arange(4), ys_rel=np.arange(4))
    ink = np.random.default_rng(84).uniform(0.1, 0.5, (1, 4, 4)).astype('f')
    wrong = ink.copy()
    wrong[0, 1:3, 1:3] += 0.07
    search = MeanSearch(ink, 0.5, "字")
    for font, sprites in [("A", wrong), ("B", ink), ("B", ink)]:
        bank = (sprites, np.array([4.0]), None, 4, 4, 0, 0)
        cfg = dict(font_path=font, native_grid=grid, size=12, no_hint=False)
        search.consider(cfg, bank, 0, 0, [0], lambda _: 0.0)
    assert len(search.seen) == 2
    assert [a["font"] for a in search.alternatives()] == ["B", "A"]
    assert search.at_noise_floor() and search.best.sse == 0.0


def test_render_refinement_accepts_a_negative_half_block_origin():
    font = resolve_font("zh")
    grid = SimpleNamespace(xs_rel=np.arange(5) * 8, ys_rel=np.arange(4) * 8)
    result = refine_render_params(
        np.zeros((1, 4, 5), dtype=np.float32), grid, font, 22, "今天明日", -4, 13,
        is_cjk=True, best_rmse=0.02, box_mean=(8, 8),
    )
    assert np.isfinite(result[-1]) and result[2] >= -4


def test_box_mean_pruning_preserves_costs_below_bound_and_ties():
    rng = np.random.default_rng(45)
    sp = rng.random((40, 14, 12), dtype=np.float32)
    sp[1::2] = sp[::2]
    obs = rng.random((3, 3, 8), dtype=np.float32)
    sx, br = np.meshgrid(np.arange(-2, 4), np.arange(3, 8))
    args = (obs, np.arange(8) * 4, np.arange(3) * 4, sp, 9, 2, 8.0,
            sx.ravel(), br.ravel(), np.full(sx.size, 3))
    opts = dict(model=MODEL_EXACT, box_mean_w=4, k_slot=7, pen_n=0.001)
    full = cjk_slot_batch(*args, **opts)[0]
    bound = float(np.median(full))
    pruned = cjk_slot_batch(*args, best_bound=bound, **opts)[0]
    np.testing.assert_allclose(full[full <= bound], pruned[full <= bound], atol=1e-6)
    assert full.argmin() == pruned.argmin()


def test_bilingual_benchmark_roundtrip(tmp_path):
    path = tmp_path / "scores.json"
    result = run_bilingual_benchmark(quick=True, out_path=path)
    assert json.loads(path.read_text(encoding="utf-8")) == result
    assert result["summary"]["all"]["grid_hits"] == 2
    for case in result["cases"]:
        assert case["truth"] == case["predicted"]
        assert case["grid"] == case["expected_grid"]
        assert any(note.startswith("mean_fit=") for note in case["notes"])
        assert case["font_candidates"][0]["font"] == case["selected_font"]
        assert case["rmse"] < 1.2
