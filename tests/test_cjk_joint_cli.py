"""CLI routing and real end-to-end smoke checks for the joint CJK decoder."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import unmosaic.cli as cli
import unmosaic.pipeline as pipeline
from unmosaic.kernel import apply_forward
from unmosaic.paths import resolve_font, utf8_env
from unmosaic.raster import render_line
from unmosaic.schema import DegradationSpec, RegionBox, RegionResult, ResidualMetrics


def _probe_image(path: Path) -> Path:
    font = resolve_font("zh")
    clean = render_line("\u660e\u5929\u516c\u56ed", font, size=36, width=180, height=60, x=14.0, baseline=44.0,
                        advance=40.0, fg=0, bg=255)
    mos = apply_forward(clean, DegradationSpec(kind="point_sample", block_x=12.0, block_y=12.0,
                                              sample_dx=0.5, sample_dy=0.5))
    canvas = np.full((120, 260), 250.0, dtype=np.float32)
    canvas[26:86, 30:210] = mos
    Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).save(path)
    return path


def _stub(spec: DegradationSpec) -> RegionResult:
    return RegionResult(region_id=1, box=RegionBox(0, 0, 8, 8), spec=spec, engine="unmosaic.cjk_perturbed",
                        best_text="\u7532", phys_only_text="\u7532", honest_text="\u7532",
                        metrics=ResidualMetrics(rmse=0.0, mae=0.0, max_err=0.0))


def _spy_lattice(monkeypatch, log: list) -> None:
    def fake(*args, **kwargs):
        log.append(("solve_cjk_or_mixed_lattice", kwargs))
        return _stub(DegradationSpec()), {}

    monkeypatch.setattr(pipeline, "solve_cjk_or_mixed_lattice", fake)


def _spy_stochastic(monkeypatch, log: list) -> None:
    def fake(*args, **kwargs):
        log.append(("solve_stochastic_line", kwargs))
        return _stub(DegradationSpec())

    monkeypatch.setattr(pipeline, "solve_stochastic_line", fake)


def _run(monkeypatch, tmp_path: Path, *extra: str) -> list[tuple[str, dict]]:
    img = _probe_image(tmp_path / "probe.png")
    log: list[tuple[str, dict]] = []
    _spy_lattice(monkeypatch, log)
    _spy_stochastic(monkeypatch, log)
    assert cli.main(["solve", str(img), "--lang", "zh", *extra]) == 0
    return log


def test_single_frame_stochastic_point_with_model_uses_the_lattice_route(monkeypatch, tmp_path):
    log = _run(monkeypatch, tmp_path, "--mode", "stochastic_point", "--count", "4", "--cjk-onnx", "stub.onnx")
    assert [name for name, _ in log] == ["solve_cjk_or_mixed_lattice"]
    assert log[0][1]["cjk_onnx"] == Path("stub.onnx")
    assert log[0][1]["count"] == 4


def test_stochastic_point_without_a_model_keeps_the_previous_route(monkeypatch, tmp_path):
    log = _run(monkeypatch, tmp_path, "--mode", "stochastic_point", "--count", "4")
    assert [name for name, _ in log] == ["solve_stochastic_line"]


def test_forced_coordinates_keep_the_previous_route(monkeypatch, tmp_path):
    log = _run(monkeypatch, tmp_path, "--mode", "stochastic_point", "--count", "4",
               "--cjk-onnx", "stub.onnx", "--x", "4", "--baseline", "40", "--advance", "40")
    assert "solve_cjk_or_mixed_lattice" not in [name for name, _ in log]


def test_custom_charset_keeps_the_previous_route(monkeypatch, tmp_path):
    log = _run(monkeypatch, tmp_path, "--mode", "stochastic_point", "--count", "4",
               "--cjk-onnx", "stub.onnx", "--charset", "\u660e\u5929\u516c\u56ed")
    assert "solve_cjk_or_mixed_lattice" not in [name for name, _ in log]


def test_extra_frame_keeps_the_previous_route(monkeypatch, tmp_path):
    img = _probe_image(tmp_path / "probe.png")
    log: list[tuple[str, dict]] = []
    _spy_lattice(monkeypatch, log)
    _spy_stochastic(monkeypatch, log)
    cli.main(["solve", str(img), "--frame", str(img), "--lang", "zh", "--mode", "stochastic_point",
              "--count", "4", "--cjk-onnx", "stub.onnx"])
    assert [name for name, _ in log] == ["solve_stochastic_line"]


def test_help_mentions_the_joint_layout_decode(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["solve", "--help"])
    assert exc.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "joint random-block layout decode" in text


def test_missing_model_reports_the_reason_without_swapping_decoders(tmp_path):
    img = _probe_image(tmp_path / "probe.png")
    proc = subprocess.run([sys.executable, "-m", "unmosaic.cli", "solve", str(img), "--lang", "zh",
                           "--mode", "stochastic_point", "--count", "4", "--block", "4",
                           "--format", "json", "--cjk-onnx", str(tmp_path / "absent.onnx")],
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=utf8_env(), timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    region = json.loads(proc.stdout)["regions"][0]
    status = region["raw_engine_meta"]["cjk_onnx"]
    assert status["status"] == "error" and "CjkModelError" in status["reason"]
    assert any(note.startswith("cjk_onnx=error") for note in region["notes"])
    assert not any(note.startswith("cjk_joint") for note in region["notes"])
    assert region["engine"] == "unmosaic.cjk_perturbed"