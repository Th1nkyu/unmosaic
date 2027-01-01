import json
from pathlib import Path

import pytest

from unmosaic.paths import (
    BIN_DIR,
    ENGINES_DIR,
    ROOT,
    resolve_font,
    utf8_env,
)
from unmosaic.schema import (
    DEGRADATION_KINDS,
    CandidateResult,
    DegradationSpec,
    PositionInfo,
    RegionBox,
    RegionResult,
    ResidualMetrics,
    SlotCandidate,
    UnmosaicReport,
)


def test_paths_point_to_workspace():
    assert ROOT == Path(__file__).resolve().parents[1]
    assert BIN_DIR == ROOT / "bin"
    assert ENGINES_DIR == ROOT / "engines"


def test_utf8_env_sets_utf8():
    env = utf8_env()
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"


def test_resolve_font_defaults_and_hints():
    zh = resolve_font("zh")
    en = resolve_font("en")
    hint = resolve_font(family_hint="Microsoft YaHei UI")
    assert zh.is_file()
    assert en.is_file()
    assert hint.is_file()
    with pytest.raises(FileNotFoundError):
        resolve_font(explicit=ROOT / "does_not_exist_font.ttf")


def test_degradation_spec_validation():
    assert "stochastic_point" in DEGRADATION_KINDS
    assert "jittered_mean" in DEGRADATION_KINDS
    assert "pixel_scatter" in DEGRADATION_KINDS

    spec = DegradationSpec(kind="point_sample", block_x=16, block_y=16, sample_dx=0.5, sample_dy=0.0)
    assert spec.block_x == 16

    with pytest.raises(ValueError, match="kind"):
        DegradationSpec(kind="invalid_mode")
    with pytest.raises(ValueError, match="sample_dx"):
        DegradationSpec(kind="point_sample", sample_dx=1.0)
    with pytest.raises(ValueError, match="sigma_x"):
        DegradationSpec(kind="gaussian_blur", sigma_x=-1.0)
    with pytest.raises(ValueError, match="block_x"):
        DegradationSpec(kind="mean_srgb", block_x=0)
    with pytest.raises(ValueError, match="scale_x"):
        DegradationSpec(kind="mean_srgb", scale_x=0.0)


def test_report_json_round_trip_with_cjk_and_mask():
    spec = DegradationSpec(kind="stochastic_point", block_x=16, block_y=16, noise_std=2.5)
    pos = PositionInfo(
        index=0,
        best_char="明",
        phys_char="明",
        display_char="□",
        tied_best=2,
        local_gap=0.1,
        is_uncertain=True,
        credible_set_95=["明", "哨"],
        top=[SlotCandidate(char="明", score=-1.2, prob=0.55)],
    )
    region = RegionResult(
        region_id=1,
        box=RegionBox(x=10, y=20, w=100, h=40),
        spec=spec,
        engine="unmosaic.stochastic",
        best_text="明天",
        phys_only_text="明天",
        honest_text="□天",
        metrics=ResidualMetrics(rmse=0.5, mae=0.3, max_err=1.2),
        positions=[pos],
        candidates=[CandidateResult(text="明天", score=-2.0, engine="unmosaic.stochastic")],
    )
    report = UnmosaicReport(images=["测试 截图.png"], regions=[region], notes=["ok"])
    text = report.to_json()
    assert "明天" in text
    assert "□天" in text
    assert "测试 截图.png" in text
    parsed = json.loads(text)
    assert parsed["regions"][0]["spec"]["kind"] == "stochastic_point"
    assert parsed["regions"][0]["positions"][0]["credible_set_95"] == ["明", "哨"]
