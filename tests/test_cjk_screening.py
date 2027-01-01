"""Optional ONNX coarse CJK screening, exercised without ONNX installed."""

from __future__ import annotations

import json

import numpy as np

from unmosaic import cjk_topk
from unmosaic.kernel import apply_forward
from unmosaic.lattice import solve_cjk_or_mixed_lattice
from unmosaic.paths import resolve_font
from unmosaic.raster import render_line
from unmosaic.schema import DegradationSpec, PositionInfo

HEAD = "的一是了我不人在他有这个上们"


def _line(text="明天公园", spec=None, size=48, advance=50.0):
    font = resolve_font("zh")
    clean = render_line(text, font, size=size, width=232, height=80, x=16, baseline=60, advance=advance)
    spec = spec or DegradationSpec(kind="mean_srgb", block_x=6.0, block_y=6.0)
    return [apply_forward(clean, spec).round()], spec, font


def test_screen_charset_keeps_half_frequency_head_and_merges_slots(monkeypatch):
    charset = HEAD + "鑫垚犇淼焱"
    monkeypatch.setattr(cjk_topk, "predict_line",
                        lambda *a, **kw: ["鑫垚犇淼", "焱鑫垚犇"])

    luma = np.zeros((40, 80), dtype=np.float32)
    luma[4:36, 4:76] = 255.0
    picked, info = cjk_topk.screen_charset("unused.onnx", luma, charset=charset, budget=8)

    assert info["status"] == "ok" and info["recommended"] == 4
    assert picked == HEAD[:4] + "鑫垚犇焱"
    assert len(picked) == 8


def test_screen_charset_tops_up_and_reports_blank(monkeypatch):
    charset = HEAD + "鑫垚犇淼焱"
    monkeypatch.setattr(cjk_topk, "predict_line", lambda *a, **kw: ["鑫"])

    luma = np.zeros((40, 80), dtype=np.float32)
    luma[4:36, 4:76] = 255.0
    picked, info = cjk_topk.screen_charset("unused.onnx", luma, charset=charset, budget=8)
    assert picked == HEAD[:4] + "我不人鑫"
    assert info["recommended"] == 1

    blank, info = cjk_topk.screen_charset("unused.onnx", np.zeros((40, 80), np.float32), charset=charset, budget=8)
    assert blank is None and info["status"] == "skipped" and info["reason"] == "blank"


def test_sparse_grid_skips_inference_and_keeps_frequency_head(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("sparse grid must not reach the model")

    monkeypatch.setattr(cjk_topk, "predict_line", _boom)
    monkeypatch.setattr(cjk_topk, "_load", _boom)
    luma = np.zeros((40, 80), dtype=np.float32)
    luma[4:36, 4:76] = 255.0
    spec = DegradationSpec(kind="mean_srgb", block_x=12.0, block_y=12.0)

    picked, info = cjk_topk.screen_charset("unused.onnx", luma, charset=HEAD, budget=8,
                                          size=48.0, count=2, spec=spec)

    assert picked is None and info["status"] == "skipped" and info["reason"] == "sparse_grid"
    assert info["blocks"] == 4.0 and info["model_budget"] == 0


def test_model_budget_ramps_with_blocks_per_em(monkeypatch):
    monkeypatch.setattr(cjk_topk, "predict_line", lambda *a, **kw: ["鑫垚犇淼"])
    luma = np.zeros((60, 240), dtype=np.float32)
    luma[8:52, 8:232] = 255.0
    charset = HEAD + "鑫垚犇淼"

    for block, expected_share in ((6.0, 0.5), (8.0, 0.25), (10.0, 0.1)):
        spec = DegradationSpec(kind="mean_srgb", block_x=block, block_y=block)
        _, info = cjk_topk.screen_charset("unused.onnx", luma, charset=charset, budget=10,
                                         size=48.0, count=1, spec=spec)
        assert info["share"] == expected_share, (block, info)
        assert info["model_budget"] == round(10 * expected_share)


def test_line_layout_centres_em_box_and_infers_baseline(monkeypatch):
    luma = np.full((60, 120), 255.0, dtype=np.float32)
    luma[18:42, 20:20 + 40] = 0.0
    seen = {}

    def _capture(model_path, ink, **kw):
        seen.update(kw)
        return ["鑫"]

    monkeypatch.setattr(cjk_topk, "predict_line", _capture)
    cjk_topk.screen_charset("unused.onnx", luma, charset="鑫垚", budget=2, size=24, count=2)

    assert seen["size"] == 24.0 and seen["count"] == 2
    assert seen["baseline"] == (18 + 41 + 1) / 2 + (0.86 - 0.5) * 24
    assert seen["x"] == (20 + 59 + 1) / 2 - 2 * 24 / 2


def test_missing_model_falls_back_to_baseline(tmp_path):
    frames, spec, font = _line()
    baseline, _ = solve_cjk_or_mixed_lattice(frames, spec, font_paths=[font], size=48, count=4)
    region, _ = solve_cjk_or_mixed_lattice(frames, spec, font_paths=[font], size=48, count=4,
                                          cjk_onnx=tmp_path / "absent.onnx")

    status = region.raw_engine_meta["cjk_onnx"]
    json.dumps(status)
    assert status["status"] == "error" and "CjkModelError" in status["reason"]
    assert status["blocks"] == 8.0
    assert any(note.startswith("cjk_onnx=error") for note in region.notes)
    assert region.best_text == baseline.best_text


def test_sparse_grid_state_reaches_notes_and_meta(tmp_path):
    spec = DegradationSpec(kind="point_sample", block_x=20.0, block_y=20.0)
    frames, spec, font = _line(spec=spec)
    baseline, _ = solve_cjk_or_mixed_lattice(frames, spec, font_paths=[font], size=48, count=4)
    region, _ = solve_cjk_or_mixed_lattice(frames, spec, font_paths=[font], size=48, count=4,
                                          cjk_onnx=tmp_path / "absent.onnx")

    status = region.raw_engine_meta["cjk_onnx"]
    assert status["status"] == "skipped" and status["reason"] == "sparse_grid"
    assert any(note.startswith("cjk_onnx=skipped") for note in region.notes)
    assert region.best_text == baseline.best_text


def test_screened_budget_keeps_full_charset_for_final_scoring(monkeypatch):
    frames, spec, font = _line()
    baseline, _ = solve_cjk_or_mixed_lattice(frames, spec, font_paths=[font], size=48, count=4)

    monkeypatch.setattr(cjk_topk, "screen_charset",
                        lambda *a, **kw: ("的一是", {"status": "ok", "budget": 3}))
    import unmosaic.lattice as lattice
    import unmosaic.raster as raster

    renders = []
    original = lattice.render_sprite_bank

    def _spy(fp, sz, cs, **kw):
        known = {id(bank) for bank in raster._SPRITE_BANK_CACHE.values()}
        bank = original(fp, sz, cs, **kw)
        if id(bank) not in known:
            renders.append((sz, len(cs)))
        return bank

    monkeypatch.setattr(lattice, "render_sprite_bank", _spy)
    raster._SPRITE_BANK_CACHE.clear()
    region, _ = solve_cjk_or_mixed_lattice(frames, spec, font_paths=[font], size=48, count=4,
                                          cjk_onnx="unused.onnx")

    assert any(note.startswith("cjk_onnx=ok s1=3/") for note in region.notes)
    assert region.best_text == baseline.best_text
    assert any(ch not in "的一是" for ch in region.best_text)
    assert len(region.candidates) >= 1 and region.positions
    widths = [width for size_px, width in renders if size_px == 48]
    assert widths and 3 not in widths, f"S1 must reuse the full bank, got {widths}"
    assert widths.count(max(widths)) == 1, f"S2 must hit the S1 full bank, got {widths}"


def test_build_col_shortlist_breaks_cost_ties_by_charset_order():
    from unmosaic.lattice import build_col_shortlist

    charset = "的一是了不人abc123"
    sprites = np.zeros((len(charset), 6, 12), dtype=np.float32)
    obs_alpha = np.zeros((6, 4), dtype=np.float32)
    xs_rel = np.arange(6, dtype=np.int32)
    ys_rel = np.arange(6, dtype=np.int32)
    advances = np.full(len(charset), 6.0, dtype=np.float32)

    picks = build_col_shortlist(obs_alpha, xs_rel, ys_rel, sprites, advances, 3, 1, charset, 0, 0,
                                m_cjk=3, m_ascii=2)

    cjk_all = [i for i, ch in enumerate(charset) if ord(ch) > 127]
    asc_all = [i for i, ch in enumerate(charset) if ord(ch) <= 127]
    expected = cjk_all[:3] + asc_all[:2]
    for col in range(obs_alpha.shape[1]):
        assert picks[col].tolist() == expected


def _position(index, char, uncertain=False):
    return PositionInfo(index=index, best_char=char, phys_char=char,
                        display_char="□" if uncertain else char, tied_best=1, local_gap=1.0,
                        is_uncertain=uncertain, credible_set_95=[char, "甲"])


def test_conflict_helper_flags_only_decided_in_alphabet_glyphs():
    from unmosaic.lattice import _cjk_onnx_conflicts

    best = "明天公园"
    positions = [_position(0, "明"), _position(1, "天", uncertain=True),
                 _position(2, "公"), _position(3, "园")]
    evidence = {"charset": "明天公园的一是了不",
                "slots": ["一的是了不", "一的是了不", "公天园明", "明天公园"]}

    conflicts = _cjk_onnx_conflicts(best, positions, evidence)

    assert conflicts == [{"index": 0, "top5": "一的是了不"}]
    assert positions[0].is_uncertain and positions[0].display_char == "□"
    assert positions[1].is_uncertain, "already uncertain slots keep their state"
    assert not positions[2].is_uncertain and not positions[3].is_uncertain
    assert positions[0].credible_set_95 == ["明", "甲"]
    assert [pos.best_char for pos in positions] == list(best)


def test_conflict_helper_skips_out_of_alphabet_blank_and_shape_mismatch():
    from unmosaic.lattice import _cjk_onnx_conflicts

    positions = [_position(0, "鑫"), _position(1, "天")]
    out_of_alphabet = {"charset": "明天公园", "slots": ["明天", "天园"]}
    assert _cjk_onnx_conflicts("鑫天", positions, out_of_alphabet) == []
    assert not any(pos.is_uncertain for pos in positions)

    blank_slot = {"charset": "明天公园", "slots": ["", "天园"]}
    assert _cjk_onnx_conflicts("明天", positions, blank_slot) == []

    short = {"charset": "明天公园", "slots": ["明天"]}
    assert _cjk_onnx_conflicts("明天", positions, short) is None
    assert _cjk_onnx_conflicts("明天", positions, {}) is None


def _patch_screen(monkeypatch, slots_for):
    calls = []

    def _fake(model_path, luma, *, charset, budget, k=128, size=None, count=None, spec=None, evidence=None):
        calls.append(spec.kind if spec is not None else None)
        if evidence is not None:
            evidence.update(charset=charset, slots=slots_for())
        return None, {"status": "ok", "budget": budget}

    monkeypatch.setattr(cjk_topk, "screen_charset", _fake)
    return calls


def test_conflict_calibration_skips_mean_lines(monkeypatch):
    frames, spec, font = _line()
    baseline, _ = solve_cjk_or_mixed_lattice(frames, spec, font_paths=[font], size=48, count=4)

    slots = ["的一是了不"] * len(baseline.positions)
    _patch_screen(monkeypatch, lambda: list(slots))
    region, _ = solve_cjk_or_mixed_lattice(frames, spec, font_paths=[font], size=48, count=4,
                                          cjk_onnx="unused.onnx")

    status = region.raw_engine_meta["cjk_onnx"]
    json.dumps(status)
    assert status["status"] == "ok" and "conflicts" not in status
    assert "conflict_calibration" not in status
    assert region.best_text == baseline.best_text
    assert all(not pos.is_uncertain for pos in region.positions) == all(not pos.is_uncertain for pos in baseline.positions)


def test_conflict_calibration_marks_absent_top_k_glyph(monkeypatch):
    point = DegradationSpec(kind="stochastic_point", block_x=6.0, block_y=6.0)
    frames, spec, font = _line(spec=point)
    baseline, _ = solve_cjk_or_mixed_lattice(frames, spec, font_paths=[font], size=48, count=4)
    decided = [i for i, pos in enumerate(baseline.positions) if not pos.is_uncertain]

    _patch_screen(monkeypatch, lambda: ["的一是了不"] * len(baseline.positions))
    region, _ = solve_cjk_or_mixed_lattice(frames, spec, font_paths=[font], size=48, count=4,
                                          cjk_onnx="unused.onnx")

    assert region.best_text == baseline.best_text
    status = region.raw_engine_meta["cjk_onnx"]
    assert [item["index"] for item in status["conflicts"]] == decided
    assert all(item["top5"] == "的一是了不" for item in status["conflicts"])
    for index in decided:
        assert region.positions[index].is_uncertain and region.positions[index].display_char == "□"
        assert region.positions[index].credible_set_95 == baseline.positions[index].credible_set_95
    assert region.honest_text == "".join(pos.display_char for pos in region.positions)
    assert region.metrics.rmse == baseline.metrics.rmse


def test_conflict_calibration_reports_shape_mismatch(monkeypatch):
    point = DegradationSpec(kind="stochastic_point", block_x=6.0, block_y=6.0)
    frames, spec, font = _line(spec=point)
    _patch_screen(monkeypatch, lambda: [])

    region, _ = solve_cjk_or_mixed_lattice(frames, spec, font_paths=[font], size=48, count=4,
                                          cjk_onnx="unused.onnx")

    status = region.raw_engine_meta["cjk_onnx"]
    assert "conflicts" not in status
    assert status["conflict_calibration"] == "skipped:evidence_shape"


def test_evidence_comes_from_the_single_inference_load(monkeypatch):
    calls = []

    class _Session:
        def run(self, _outputs, feeds):
            return [np.zeros((feeds["images"].shape[0], 3), dtype=np.float32)]

    def _fake_load(path):
        calls.append(path)
        return _Session(), "甲乙丙"

    monkeypatch.setattr(cjk_topk, "_load", _fake_load)
    luma = np.full((48, 64), 255.0, dtype=np.float32)
    luma[6:40, 8:56] = 0.0
    evidence = {}
    cjk_topk.screen_charset("unused.onnx", luma, charset="甲乙丙", budget=6, size=32.0, count=1,
                            spec=DegradationSpec(kind="mean_srgb", block_x=2.0, block_y=2.0),
                            evidence=evidence)

    assert len(calls) == 1, f"expected one model load, got {calls}"
    assert evidence["charset"] == "甲乙丙" and len(evidence["slots"]) == 1


def test_failed_inference_leaves_evidence_empty(monkeypatch):
    def _boom(path):
        raise cjk_topk.CjkModelError("boom")

    monkeypatch.setattr(cjk_topk, "_load", _boom)
    luma = np.full((48, 64), 255.0, dtype=np.float32)
    luma[6:40, 8:56] = 0.0
    evidence = {}
    picked, info = cjk_topk.screen_charset("unused.onnx", luma, charset="甲乙丙", budget=6, size=32.0,
                                          count=1, spec=DegradationSpec(kind="mean_srgb", block_x=2.0, block_y=2.0),
                                          evidence=evidence)

    assert picked is None and info["status"] == "error"
    assert evidence == {}
