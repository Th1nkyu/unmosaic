"""Independent forward checks for small contrast and grid perturbations."""

import numpy as np
import pytest

from unmosaic.grid import _sample_indices, extract_active_alpha_grids
from unmosaic.kernel import apply_forward
from unmosaic.lattice import solve_proportional_lattice
from unmosaic.mean_fit import MeanFit, fit_mean_line
from unmosaic.paths import resolve_font
from unmosaic.raster import render_line, render_sprite_bank
from unmosaic.rescorer import NullRescorer, rescore_with_physical_gate
from unmosaic.schema import DegradationSpec


CS = "abcdefghijklmnopqrstuvwxyz0123456789 "


@pytest.mark.parametrize("step", [3, 5, 7, 9])
def test_odd_point_grid_matches_forward_sampling(step):
    yy, xx = np.indices((step * 5, step * 10))
    clean = (60 + yy + xx).astype(np.float32)
    spec = DegradationSpec(kind="point_sample", block_x=step, block_y=step, sample_dx=0.25, sample_dy=0.75)
    (obs,), xs, ys, *_ = extract_active_alpha_grids([apply_forward(clean, spec)], spec)
    # Ignore the virtual blank row/column added to a fully occupied grid.
    assert np.all(np.diff(xs) == step) and np.all(np.diff(ys) == step)
    sampled = clean[int(step * 0.75)::step, int(step * 0.25)::step]
    np.testing.assert_allclose(obs[1:, 1:], 1 - sampled / 255.0, atol=1e-6)


def test_point_sampling_preserves_phase_on_fractional_grid():
    step = 15.2087
    centers = 67.162 + (np.arange(20) + 0.5) * step
    points = _sample_indices(centers, step, 0.5, "point_sample")
    np.testing.assert_array_equal(points, np.rint(centers))
    assert set(np.diff(points)) == {15, 16}


def test_mean_search_includes_odd_sizes_when_ink_fills_two_block_rows():
    fonts = [resolve_font("en", family_hint=name) for name in ("arial", "segoe ui", "segoe ui variable")]
    truth = "one more time"
    clean = render_line(truth, fonts[1], 21, 336, 48, x=16, baseline=30, fg=12).astype(float)
    shifted = 0.82 * clean + 0.18 * np.roll(clean, 1, axis=0)
    shifted = 0.66 * shifted + 0.34 * np.roll(shifted, -1, axis=1)
    cells = np.rint(shifted.reshape(6, 8, 42, 8).mean(axis=(1, 3)))
    obs = cells.repeat(8, axis=0).repeat(8, axis=1)
    spec = DegradationSpec(kind="mean_srgb", block_x=8, block_y=8)
    (alpha,), *_ = extract_active_alpha_grids([obs], spec)
    assert np.count_nonzero(alpha.max(axis=1) > 0.04) == 2
    reg, cal = solve_proportional_lattice([obs], spec, charset=CS, font_paths=fonts, lang="auto", lm_weight=0.2)
    assert reg.best_text.strip() == truth
    assert cal["size"] == 21
    assert reg.metrics.rmse < 0.5


def test_robust_line_fit_rejects_outlier_and_preserves_cached_sprites():
    font = resolve_font("en", explicit="arial")
    text = "see you tomorrow"
    clean = render_line(text, font, 18, 224, 48, x=16, baseline=30, fg=17)
    # Independent bilinear translation before averaging.
    shifted = 0.7 * clean + 0.3 * np.roll(clean, -1, axis=1)
    shifted = 0.6 * shifted + 0.4 * np.roll(shifted, 1, axis=0)
    spec = DegradationSpec(kind="mean_srgb", block_x=8, block_y=8)
    (obs,), _, _, xc, yc = extract_active_alpha_grids([apply_forward(shifted, spec)], spec)
    sp, adv, _, _, _, by, xp = render_sprite_bank(font, 18, CS, box_mean=(8, 8))
    original = sp.copy()
    ids = [CS.index(c) for c in text]
    xs = xc.astype(np.int32) - 16 + xp
    ys = yc.astype(np.int32) - 30 + by
    corrupted = np.stack([obs, obs])
    corrupted[0, 1, 3] += 0.12
    fit, sse, robust = fit_mean_line(corrupted, ids, sp, adv, xs, ys)
    assert fit.gain == pytest.approx(238 / 255, abs=0.01)
    assert fit.dx == pytest.approx(-0.3, abs=0.04)
    assert fit.dy == pytest.approx(0.4, abs=0.04)
    assert 0.01 < sse < 0.02  # the corrupt block still contributes to reported SSE
    assert robust < 0.001
    fit.transform(sp)
    np.testing.assert_array_equal(sp, original)
    blank = np.zeros_like(sp)
    assert fit_mean_line(corrupted, ids, blank, adv, xs, ys)[0] == MeanFit()


@pytest.mark.parametrize("model,ink", [("exact", 10), ("continuous_psf", 0)])
def test_mean_confounder_uses_whole_line_physics(model, ink):
    font = resolve_font("en", family_hint="segoe ui variable")
    truth = "text it is a example words"
    clean = render_line(truth, font, 15, 230, 36, x=13, baseline=18, fg=ink)
    spec = DegradationSpec(kind="mean_srgb", block_x=9, block_y=9)
    reg, cal = solve_proportional_lattice(
        [apply_forward(clean, spec)], spec, charset=CS, font_paths=[font], size=15,
        lang="auto", lm_weight=0.2, likelihood_model=model,
    )
    assert reg.best_text.strip() == truth
    assert reg.metrics.rmse < 0.02
    if ink:
        assert cal["mean_fit"].gain == pytest.approx(1 - ink / 255, abs=0.001)
    assert "□" in reg.honest_text
    assert all(a == "□" or a == b for a, b in zip(reg.honest_text, reg.best_text))


def test_multiframe_mean_uses_all_observations_and_reports_same_rmse_in_either_order():
    font = resolve_font("en", explicit="arial")
    truth = "hello world"
    spec = DegradationSpec(kind="mean_srgb", block_x=8, block_y=8)
    clean = render_line(truth, font, 18, 176, 48, x=16, baseline=26)
    obs = apply_forward(clean, spec)
    # A small contrast mismatch in only one frame cannot be fit exactly.
    frames = [obs, 255.0 - (255.0 - obs) * 0.96]
    kwargs = dict(charset=CS, font_paths=[font], size=18, lang="en", lm_weight=0.2)
    forward, _ = solve_proportional_lattice(frames, spec, **kwargs)
    reverse, _ = solve_proportional_lattice(frames[::-1], spec, **kwargs)
    assert forward.best_text.strip() == reverse.best_text.strip() == truth
    assert forward.metrics.rmse > 0.1
    assert forward.metrics.rmse == pytest.approx(reverse.metrics.rmse, abs=0.001)


def test_mean_refit_keeps_initial_spelling_in_the_search():
    # A narrow re-search used to move the origin by 1 px and replace the
    # first word with a longer lookalike, losing the initial beam's best path.
    fonts = [resolve_font("en", family_hint=name) for name in ("arial", "segoe ui", "segoe ui variable")]
    truth = "the sun is out"
    clean = render_line(truth, fonts[1], 15, 280, 40, x=16, baseline=23, fg=6).astype(float)
    shifted = 0.87 * clean + 0.13 * np.roll(clean, 1, axis=0)
    shifted = 0.72 * shifted + 0.28 * np.roll(shifted, 1, axis=1)
    cells = np.rint(shifted.reshape(5, 8, 35, 8).mean(axis=(1, 3)))
    cells += np.random.default_rng(73).normal(0, 0.8, cells.shape)
    obs = cells.clip(0, 255).repeat(8, axis=0).repeat(8, axis=1)
    reg, _ = solve_proportional_lattice(
        [obs], DegradationSpec(kind="mean_srgb", block_x=8, block_y=8),
        charset=CS, font_paths=fonts, lang="auto", lm_weight=0.2,
    )
    assert reg.best_text.strip() == truth
    assert any(note.startswith("mean_fit=") for note in reg.notes)


def test_noise_calibration_preserves_ties_and_physical_gate():
    candidates = [dict(text=word, phys_cost=error**2 * 20, alpha_rmse=error)
                  for word, error in [("text", 0.01), ("test", 0.01), ("next", 0.04)]]
    for sigma in (0.01, 0.06):
        ranked, honest, _ = rescore_with_physical_gate(
            candidates, model="exact", n_active_blocks=20, lm_weight=0.2,
            rescorer=NullRescorer(), phys_gate=0.008, posterior_sigma=sigma,
        )
        assert [c["text"] for c in ranked] == ["text", "test"]
        assert [c["prob"] for c in ranked] == [0.5, 0.5]
        assert honest == "te□t"
