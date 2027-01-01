"""Joint random-block CJK fit, exercised against a stub coarse model."""

from __future__ import annotations

import numpy as np
import pytest

import unmosaic.cjk_joint as cjk_joint
import unmosaic.cjk_topk as cjk_topk
from unmosaic.cjk_joint import JointFit, _logit_costs, fit_joint
from unmosaic.cjk_topk import CjkModelError
from unmosaic.grid import NativeGrid
from unmosaic.kernel import apply_forward
from unmosaic.lattice import build_mixed_charset, solve_cjk_or_mixed_lattice, _load_top_cjk_chars
from unmosaic.paths import resolve_font
from unmosaic.raster import render_line
from unmosaic.rescorer import NullRescorer, rescore_with_physical_gate
from unmosaic.schema import DegradationSpec

CHARSET = "\u7532\u4e59\u4e19\u4e01"
MODEL_CHARSET = CHARSET
# The model strongly prefers the blank glyph, so any unbounded blend of the
# priors would drag the physical winner off its optimum.
LOGITS = np.array([[-50.0, 50.0, 0.0, 0.0], [-50.0, 50.0, 0.0, 0.0]], dtype=np.float32)


def _bank(n_c: int = 4, h: int = 16, w: int = 32) -> np.ndarray:
    """Glyph 0 is solid ink, glyph 1 is blank, the rest are half covered."""
    bank = np.zeros((n_c, h, w), dtype=np.float32)
    bank[0] = 0.8
    bank[2, :, : w // 2] = 0.8
    bank[3, : h // 2, :] = 0.8
    return bank


def _grid(obs: np.ndarray | None = None) -> NativeGrid:
    cols = np.arange(0, 48, 4, dtype=np.int32)
    rows = np.arange(0, 16, 4, dtype=np.int32)
    obs = np.full((rows.size, cols.size), 0.8, dtype=np.float32) if obs is None else obs
    return NativeGrid(obs_alphas=[obs], xs_rel=cols, ys_rel=rows, xs_nat=cols.astype(np.float64),
                      ys_nat=rows.astype(np.float64), scale_x=1.0, scale_y=1.0, b_lo=0, b_hi=15,
                      is_alternating=False, edge_resid=0.0, label="joint")


def _spec(**kw) -> DegradationSpec:
    base = dict(kind="stochastic_point", block_x=4.0, block_y=4.0, sample_dx=0.0, sample_dy=0.0,
                noise_std=0.0, dither_bound=0.0, fg=0, bg=255)
    return DegradationSpec(**{**base, **kw})


def _coarse(n_slots: int = 2) -> np.ndarray:
    return np.tile(np.arange(len(CHARSET), dtype=np.float32), (n_slots, 1))


def _model(slots: list[str], charset: str = MODEL_CHARSET, logits: np.ndarray | None = None):
    rows = logits if logits is not None else LOGITS

    def predict(model_path, ink, *, x, baseline, size, advance, count, k=128, _evidence=None):
        assert np.asarray(ink).ndim == 2
        if _evidence is not None:
            _evidence["charset"] = charset
            _evidence["slots"] = list(slots)
            _evidence["logits"] = np.array(rows, dtype=np.float32)
        return list(slots)

    return predict


def _fit(monkeypatch, **kw):
    monkeypatch.setattr(cjk_joint, "predict_line", kw.pop("predict", _model([CHARSET, CHARSET])))
    params = dict(model_path="stub.onnx", spec=_spec(), grid=_grid(), banks={False: _bank()},
                  base_y=0, x_pad=0, size=24, advance=24.0, sx=0, baseline=0,
                  charset=CHARSET, coarse=_coarse(), evidence={})
    params.update(kw)
    return fit_joint(**params)


def test_zero_cost_suffix_refines_origin_and_keeps_physical_optimum(monkeypatch):
    fitted = _fit(monkeypatch)
    assert fitted is not None
    # Observed blocks were built from glyph 0 on the declared grid, so the
    # shared origin search must leave that origin alone.
    assert (fitted.sx, fitted.baseline) == (0, 0)
    assert fitted.physical.shape == (2, len(CHARSET))
    assert fitted.penalty.shape == (2, len(CHARSET))
    assert fitted.outside == 0.0
    assert [int(row.argmin()) for row in fitted.physical] == [0, 0]
    assert fitted.diagnostics["classes"] == len(CHARSET)
    assert fitted.no_hint is False


def test_logit_penalty_is_bounded_and_never_outweighs_physics(monkeypatch):
    fitted = _fit(monkeypatch)
    # A 100 nat preference is tempered to 0.35 * 10 = 3.5 per slot.
    assert float(fitted.penalty.max()) == pytest.approx(3.5, abs=1e-6)
    assert float(fitted.penalty[0, 1]) == 0.0
    gap = float(fitted.physical[0, 1] - fitted.physical[0, 0])
    assert gap > float(fitted.penalty[0, 0])


def test_candidates_always_include_the_pure_physical_path(monkeypatch):
    fitted = _fit(monkeypatch)
    ranked, pure = fitted.candidates([(0.0, "\u4e59\u4e59")], CHARSET)
    assert pure == "\u7532\u7532"
    texts = [item["text"] for item in ranked]
    assert texts[0] == "\u4e59\u4e59" and pure in texts
    by_text = {item["text"]: item for item in ranked}
    physical_best = float(fitted.outside + fitted.physical.min(axis=1).sum(dtype=np.float64))
    # phys_cost stays a pure physical quantity, so the gate cannot see the model.
    assert by_text[pure]["phys_cost"] == pytest.approx(physical_best, abs=1e-6)
    assert by_text[pure]["visual_cost"] == pytest.approx(float(fitted.penalty[0, 0] + fitted.penalty[1, 0]))
    recomputed = float(fitted.outside + fitted.physical[np.arange(2), [1, 1]].sum(dtype=np.float64))
    assert by_text["\u4e59\u4e59"]["phys_cost"] == pytest.approx(recomputed, abs=1e-6)


def test_blank_slot_carries_no_logit_penalty(monkeypatch):
    fitted = _fit(monkeypatch, predict=_model([CHARSET, ""]))
    assert fitted is not None
    assert np.all(fitted.penalty[1] == 0.0)
    assert float(fitted.penalty[0, 0]) > 0.0


def test_logit_costs_uses_a_typical_cost_for_missing_classes():
    logits = np.array([[4.0, 0.0, -4.0]], dtype=np.float32)
    evidence = {"logits": logits, "charset": "ab", "slots": ["ab"]}
    costs = _logit_costs(evidence, "abc")
    assert costs.shape == (1, 3)
    # The unseen third class receives the median of the observed deltas,
    # which are 0.0 for the best class and 4.0 for the runner up.
    assert float(costs[0, 2]) == pytest.approx(0.35 * 2.0, abs=1e-6)
    assert float(costs[0, 0]) == 0.0


def test_blank_slot_zeros_every_cost():
    evidence = {"logits": np.array([[9.0, -9.0]], dtype=np.float32), "charset": "ab", "slots": [""]}
    assert np.all(_logit_costs(evidence, "ab") == 0.0)


def test_blank_or_sparse_grids_fall_back(monkeypatch):
    blank = np.zeros((4, 12), dtype=np.float32)
    assert _fit(monkeypatch, grid=_grid(blank)) is None
    assert _fit(monkeypatch, spec=_spec(block_x=5.0)) is None
    assert _fit(monkeypatch, size=8) is None
    assert _fit(monkeypatch, advance=40.0) is None
    assert _fit(monkeypatch, spec=_spec(kind="mean_srgb")) is None


def test_alternating_grid_falls_back(monkeypatch):
    grid = _grid()
    grid.is_alternating = True
    assert _fit(monkeypatch, grid=grid) is None


def test_all_blank_slots_fall_back(monkeypatch):
    assert _fit(monkeypatch, predict=_model(["", ""])) is None


def test_model_alphabet_missing_the_candidate_set_falls_back(monkeypatch):
    assert _fit(monkeypatch, predict=_model([CHARSET, CHARSET], charset="XYZ")) is None


def test_model_error_propagates_for_the_caller_to_fall_back(monkeypatch):
    def boom(*args, **kwargs):
        raise CjkModelError("coarse CJK model not found: stub.onnx")

    with pytest.raises(CjkModelError):
        _fit(monkeypatch, predict=boom)


def test_physical_gate_ignores_the_model_penalty():
    candidates = [
        dict(text="\u7532\u7532", phys_cost=0.0, visual_cost=40.0),
        dict(text="\u4e59\u4e59", phys_cost=90.0, visual_cost=-500.0),
    ]
    ranked, honest, gate = rescore_with_physical_gate(
        [dict(c) for c in candidates], model=2, n_active_blocks=50, lm_weight=0.0,
        rescorer=NullRescorer(), lang="zh")

    assert gate == pytest.approx(12.0)
    assert [item["text"] for item in ranked] == ["\u7532\u7532"]
    assert honest == "\u7532\u7532"
    assert ranked[0]["total_cost"] == pytest.approx(40.0)


def test_gate_orders_admissible_paths_by_visual_cost():
    candidates = [
        dict(text="\u7532\u4e59", phys_cost=1.0, visual_cost=0.0),
        dict(text="\u7532\u4e19", phys_cost=2.0, visual_cost=-1.5),
    ]
    ranked, _, _ = rescore_with_physical_gate(
        [dict(c) for c in candidates], model=2, n_active_blocks=50, lm_weight=0.0,
        rescorer=NullRescorer(), lang="zh")
    assert [item["text"] for item in ranked] == ["\u7532\u4e19", "\u7532\u4e59"]
    assert ranked[0]["total_cost"] == pytest.approx(0.5)
    assert ranked[1]["total_cost"] == pytest.approx(1.0)


def test_joint_fit_candidates_reports_both_cost_views(monkeypatch):
    fitted = _fit(monkeypatch)
    ranked, _ = fitted.candidates([(0.0, "\u4e59\u4e59")], CHARSET)
    assert {item["text"] for item in ranked} == {"\u4e59\u4e59", "\u7532\u7532"}
    assert all(set(item) == {"text", "phys_cost", "visual_cost"} for item in ranked)


def test_joint_fit_is_a_jointfit(monkeypatch):
    assert isinstance(_fit(monkeypatch), JointFit)


def _noise_obs(count: int = 8, paper: np.ndarray | None = None, mids: np.ndarray | None = None) -> np.ndarray:
    """Mosaic levels with countable mid tones and a controllable paper floor."""
    paper = np.zeros(30, dtype=np.float32) if paper is None else paper
    mids = np.arange(20, 20 + count, dtype=np.float32) / 255.0 if mids is None else mids
    cols = max(1, paper.size // 4)
    rows = -(-paper.size // cols)
    pad = np.zeros(rows * cols - paper.size, dtype=np.float32)
    body = np.concatenate([paper, pad]).reshape(rows, cols)
    return np.concatenate([body.ravel(), np.asarray(mids, dtype=np.float32)]).reshape(-1, 1).astype(np.float32)


def test_observation_sigma_clean_quantized_background_stays_tight():
    sigma = cjk_joint._observation_sigma(_noise_obs(), _spec(), 8)
    assert sigma == pytest.approx(0.45 / 255, abs=1e-9)


def test_observation_sigma_widens_with_jittered_paper_floor():
    paper = np.concatenate([np.zeros(15, dtype=np.float32), np.full(15, 3.0 / 255, dtype=np.float32)])
    sigma = cjk_joint._observation_sigma(_noise_obs(paper=paper), _spec(), 8)
    # The 84th percentile of the near-zero blocks is one standard deviation.
    assert sigma == pytest.approx(3.0 / 255, abs=1e-9)


def test_observation_sigma_ignores_a_thin_paper_sample():
    paper = np.concatenate([np.zeros(4, dtype=np.float32), np.full(4, 8.0 / 255, dtype=np.float32)])
    assert paper.size < 24
    sigma = cjk_joint._observation_sigma(_noise_obs(paper=paper), _spec(), 8)
    assert sigma == pytest.approx(0.45 / 255, abs=1e-9)


def test_observation_sigma_honours_explicit_noise_std():
    paper = np.concatenate([np.zeros(15, dtype=np.float32), np.full(15, 2.0 / 255, dtype=np.float32)])
    obs = _noise_obs(paper=paper)
    assert cjk_joint._observation_sigma(obs, _spec(), 8) == pytest.approx(2.0 / 255, abs=1e-9)
    declared = cjk_joint._observation_sigma(obs, _spec(noise_std=6.0), 8)
    assert declared == pytest.approx(6.0 / 255, abs=1e-9)


def test_observation_sigma_counts_declared_dither():
    obs = _noise_obs()
    six = cjk_joint._observation_sigma(obs, _spec(noise_std=6.0), 8)
    dithered = cjk_joint._observation_sigma(obs, _spec(dither_bound=10.0), 8)
    assert dithered == pytest.approx(six, abs=1e-9)
    assert dithered > 0.45 / 255


def test_observation_sigma_falls_back_when_levels_are_not_quantized():
    mids = np.arange(20, 28, dtype=np.float32) / 255.0 + 0.5 / 255
    sigma = cjk_joint._observation_sigma(_noise_obs(mids=mids), _spec(), 8)
    assert sigma == pytest.approx(0.009, abs=1e-9)


def test_fit_joint_reports_the_estimated_sigma(monkeypatch):
    fitted = _fit(monkeypatch)
    assert fitted.diagnostics["sigma"] == pytest.approx(0.45 / 255, abs=1e-9)
    noisy = _fit(monkeypatch, spec=_spec(noise_std=6.0))
    assert noisy.diagnostics["sigma"] == pytest.approx(6.0 / 255, abs=1e-9)


class _FakeSession:
    """Minimal ORT session: one strong class per tile, optional later failure."""

    def __init__(self, charset: str, fail_after: int | None = None) -> None:
        self.charset = charset
        self.fail_after = fail_after
        self.calls = 0

    def run(self, _outputs, feeds):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("simulated inference failure")
        rows = int(feeds["images"].shape[0])
        logits = np.zeros((rows, len(self.charset)), dtype=np.float32)
        logits[:, 0] = 20.0
        return [logits]


def _joint_line():
    font = resolve_font("zh")
    clean = render_line("甲乙", font, size=36, width=100, height=52, x=8.0, baseline=34.0,
                        advance=36.0, fg=0, bg=255)
    spec = DegradationSpec(kind="stochastic_point", block_x=6.0, block_y=6.0, sample_dx=0.0,
                           sample_dy=0.0, jitter_radius=1.0, fg=0, bg=255)
    crop = apply_forward(clean, spec, rng=np.random.default_rng(3)).round().astype(np.float32)
    return crop, spec, font


def _fake_model(monkeypatch, *, fail_after: int | None = None) -> _FakeSession:
    # An exported model need not sort equal-frequency characters in the
    # same order as the machine running the decoder.
    charset = _load_top_cjk_chars(3500)[::-1]
    session = _FakeSession(charset, fail_after=fail_after)
    monkeypatch.setattr(cjk_topk, "_load", lambda _path: (session, charset))
    return session


def _capture_joint_charsets(monkeypatch) -> list[str]:
    seen: list[str] = []
    real = cjk_joint.fit_joint

    def wrapped(*args, **kwargs):
        seen.append(kwargs["charset"])
        return real(*args, **kwargs)

    monkeypatch.setattr(cjk_joint, "fit_joint", wrapped)
    return seen


def test_lattice_joint_expands_the_default_frequency_head_to_3507(monkeypatch):
    session = _fake_model(monkeypatch)
    seen = _capture_joint_charsets(monkeypatch)
    crop, spec, font = _joint_line()
    region, _ = solve_cjk_or_mixed_lattice([crop], spec, font_paths=[font], size=36, count=2,
                                          cjk_onnx="fake.onnx")
    info = region.raw_engine_meta["cjk_onnx"]
    # The default run decodes a 2007-char frequency head, then merges the model's
    # 3500-char alphabet into it. The union is the full 3507 default charset.
    assert len(seen) == 1
    assert set(seen[0]) == set(build_mixed_charset("zh", top_n_cjk=3500))
    assert len(seen[0]) == 3507
    assert seen[0].startswith(build_mixed_charset("zh", top_n_cjk=2000)[:2000])
    assert info["joint"]["status"] == "ok" and info["joint"]["classes"] == 3507
    assert "cjk_joint=random_block" in region.notes
    assert session.calls >= 2


def test_lattice_joint_respects_an_explicit_top_n_chars_limit(monkeypatch):
    _fake_model(monkeypatch)
    seen = _capture_joint_charsets(monkeypatch)
    crop, spec, font = _joint_line()
    region, _ = solve_cjk_or_mixed_lattice([crop], spec, font_paths=[font], size=36, count=2,
                                          top_n_chars=500, cjk_onnx="fake.onnx")
    info = region.raw_engine_meta["cjk_onnx"]
    assert seen == [build_mixed_charset("zh", top_n_cjk=500)]
    assert len(seen[0]) == 507
    assert info["joint"]["status"] == "ok" and info["joint"]["classes"] == 507


def test_lattice_joint_falls_back_when_real_logits_become_unavailable(monkeypatch):
    session = _fake_model(monkeypatch, fail_after=1)
    crop, spec, font = _joint_line()
    region, _ = solve_cjk_or_mixed_lattice([crop], spec, font_paths=[font], size=36, count=2,
                                          cjk_onnx="fake.onnx")
    info = region.raw_engine_meta["cjk_onnx"]
    assert session.calls == 2
    assert info["joint"]["status"] == "error"
    assert "inference failed" in info["joint"]["reason"]
    assert "cjk_joint=random_block" not in region.notes
    assert region.best_text and region.honest_text
