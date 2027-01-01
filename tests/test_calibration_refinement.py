"""Regression tests for adjacent-origin search, glyph reuse and ambiguous sampling."""

import string
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest

from unmosaic import raster
from unmosaic.detect import probe_region_degradation
from unmosaic.kernel import apply_forward
from unmosaic.lattice import solve_cjk_or_mixed_lattice, solve_proportional_lattice
from unmosaic.mean_fit import MeanFit, MeanSearch
from unmosaic.native import cjk_slot_batch
from unmosaic.paths import FONTS_DIR, resolve_font
from unmosaic.schema import DegradationSpec


@pytest.mark.parametrize("dx,dy", [(-0.6, 0.4), (0.4, -0.6), (0.0, 0.0), (-0.1, 0.0)])
def test_sampled_rows_match_full_shift_with_blank_halo(dx, dy):
    sp = np.random.default_rng(37).random((19, 24, 13), dtype=np.float32)
    rows = np.array([-3, -1, 0, 1, 7, 7, 19, 23, 24, 27])
    fit = MeanFit(0.93, dx, dy)
    expected = fit.transform(sp)[:, rows.clip(0, 23)]
    expected[:, (rows < 0) | (rows >= 24)] = 0
    np.testing.assert_array_equal(fit.transform_rows(sp, rows), expected)


def test_freetype_cache_shares_raw_glyphs_across_pitches(monkeypatch):
    monkeypatch.setattr(raster, "_RAW_PREFIX_CACHE", OrderedDict())
    monkeypatch.setattr(raster, "_SPRITE_BANK_CACHE", OrderedDict())
    font = resolve_font("zh")
    raster.render_sprite_bank(font, 19, "时间", box_mean=(6, 7))
    raster.render_sprite_bank(font, 19, "时间过得快", box_mean=(9, 8))
    assert len(raster._RAW_PREFIX_CACHE) == 1
    text = "时间过"
    bank = raster.render_sprite_bank(font, 19, text, box_mean=(8, 12))
    sp, adv, _, height, width, by, xp = bank
    expected = np.stack([raster.render_line(c, font, 19, width, height, x=xp, baseline=by, fg=1, bg=0) for c in text])
    np.testing.assert_array_equal(sp, raster._box_mean_2d(expected, 8, 12))
    np.testing.assert_array_equal(adv, [19, 19, 19])
    assert len(raster._RAW_PREFIX_CACHE) == 1


def _perturbed_line(text, font, size, b, x, baseline, dx, dy, fg, seed):
    img = raster.render_line(text, font, size, b * 30, b * 8, x=x, baseline=baseline, fg=fg).astype(float)
    for axis, delta in [(0, dy), (1, dx)]:
        img = (1 - abs(delta)) * img + abs(delta) * np.roll(img, int(np.sign(delta)), axis=axis)
    cells = img.reshape(8, b, 30, b).mean((1, 3))
    noise = np.random.default_rng(seed).normal(0.0, 0.8, cells.shape)
    return np.rint(cells + noise).clip(0, 255).repeat(b, 0).repeat(b, 1)[3:, 2:]


@pytest.mark.parametrize("text,b,dx,dy,fg,seed", [
    ("早上好啊", 9, -0.38, -0.39, 19, 430),
    ("早上好啊", 9, -0.38, -0.39, 19, 1),
    ("他每天都很忙", 8, -0.2, 0.01, 16, 430),
])
def test_small_cjk_neighboring_sizes_and_advance_compensation(text, b, dx, dy, fg, seed):
    fonts = [FONTS_DIR / name for name in ("msyh.ttc", "simhei.ttf", "simsun.ttc")]
    img = _perturbed_line(text, fonts[2], 19, b, 21, 42, dx, dy, fg, seed)
    reg, cal = solve_cjk_or_mixed_lattice([img], probe_region_degradation(img), font_paths=fonts, top_n_chars=1000)
    assert reg.best_text == text
    assert cal["size"] == 19
    assert reg.metrics.rmse < 1.1


def test_english_fitted_origin_can_change_a_short_first_word():
    fonts = [FONTS_DIR / name for name in ("arial.ttf", "segoeui.ttf", "SegUIVar.ttf", "tahoma.ttf")]
    text = "i need a new phone"
    img = _perturbed_line(text, fonts[1], 14, 9, 23, 30, 0.05, 0.4, 13, 732)
    reg, _ = solve_proportional_lattice([img], probe_region_degradation(img), font_paths=fonts,
                                        charset=string.ascii_lowercase + string.digits + " ", lm_weight=0.2)
    assert reg.best_text.strip() == text
    assert reg.metrics.rmse < 1.1


def test_sparse_point_spacing_keeps_ambiguous_readings():
    text, font = "明天公园", resolve_font("zh")
    spec = DegradationSpec(kind="point_sample", block_x=20, block_y=20)
    img = raster.render_line(text, font, 48, 232, 80, x=16, baseline=60, advance=50)
    reg, cal = solve_cjk_or_mixed_lattice([apply_forward(img, spec).round()], spec, font_paths=[font], size=48, count=4)
    assert cal["advance"] == 50
    assert reg.metrics.rmse < 0.01
    tied = {c.text for c in reg.candidates if c.score < 0.01}
    assert text in tied and len(tied) > 1
    for pos in reg.positions:
        if len({s[pos.index] for s in tied}) > 1:
            assert pos.is_uncertain and pos.display_char == "□"


def test_length_penalty_applies_to_acceptance_but_keeps_physical_error_pure():
    grid = SimpleNamespace(xs_rel=np.arange(4), ys_rel=np.arange(4))
    cfg = dict(font_path="A", size=18, no_hint=False, native_grid=grid)
    ink = np.full((1, 4, 4), 0.35, dtype=np.float32)
    bank = (ink, np.array([4.0]), None, 4, 4, 0, 0)
    search = MeanSearch(ink, 0.003, "字")
    # Appending out-of-view glyphs leaves the observations indistinguishable.
    search.consider(cfg, bank, 0, 0, [0] * 4, lambda _: 0.0, length_cost=0.003)
    assert search.best is None
    search.consider(cfg, bank, 0, 0, [0] * 2, lambda _: 0.0, length_cost=0.001)
    assert search.best.sse == 0 and search.best.cost == pytest.approx(0.001)


def test_grouped_point_pruning_preserves_all_equal_origins():
    # Every origin ties at the supplied bound after the first glyph. Only
    # the final physical matrix can tell which characters share that score.
    blank = np.zeros((1, 3, 6), dtype=np.float32)
    glyphs = np.zeros((16, 10, 12), dtype=np.float32)
    glyphs[1:] = 1.0
    sx, br = np.meshgrid(np.arange(6), np.arange(3, 7))
    for threads in (1, 4):
        scores, _, _ = cjk_slot_batch(
            blank, np.arange(6) * 4, np.arange(3) * 2, glyphs, 6, 1, 8,
            sx.ravel(), br.ravel(), np.full(sx.size, 3), pen_n=0.125, best_bound=0.375, max_threads=threads,
        )
        np.testing.assert_array_equal(scores, np.full(sx.size, 0.375))
