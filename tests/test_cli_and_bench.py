import json
import subprocess
from pathlib import Path

from unmosaic.bench import run_benchmark
from unmosaic.paths import UNPIXEL_DIR, VENV_PYTHON, utf8_env


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(VENV_PYTHON), "-m", "unmosaic.cli", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=utf8_env(),
        timeout=120,
    )


def test_cli_check_passes():
    proc = _run_cli("check")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "unpixel.exe" in proc.stdout


def test_cli_detect_json():
    img = UNPIXEL_DIR / "testdata" / "fixtures" / "text_hello.png"
    proc = _run_cli("detect", str(img), "--format", "json")
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert "regions" in data and len(data["regions"]) >= 1


def test_perturbations_bench_reports_each_condition(tmp_path: Path):
    out = tmp_path / "perturbations.json"
    proc = _run_cli("bench", "--perturbations", "--quick", "--out", str(out))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    cases = report["cases"]
    assert {c["condition"] for c in cases} == {"clean", "gray", "subpixel", "combined"}
    assert report["summary"]["all"]["count"] == len(cases) == 4
    assert report["summary"]["clean"]["hits"] == 1
    assert report["summary"]["combined"]["hits"] == 1
    assert report["summary"]["all"]["hits"] == sum(c["predicted"] == c["truth"] for c in cases)
    assert report["summary"]["all"]["char_error_rate"] == round(
        sum(c["edits"] for c in cases) / sum(len(c["truth"]) for c in cases), 5
    )


def test_bench_quick_proves_6_quadrant_superset_and_stochastic_breakthrough(tmp_path: Path):
    out_json = tmp_path / "bench.json"
    summary = run_benchmark(quick=True, out_path=out_json)
    assert out_json.is_file()
    engines = summary["engines"]

    # Coverage superset: unmosaic covers 6/6 quadrants; each standalone covers <= 3/6
    assert engines["unmosaic"]["quadrants_supported"] == 6
    assert engines["unpixel"]["quadrants_supported"] <= 3
    assert engines["mosaic-lens"]["quadrants_supported"] <= 3
    assert engines["wechat-mosaic"]["quadrants_supported"] <= 3

    assert summary["quadrants"]["Q3_zh_mosaic"]["unmosaic"]["point_sample_engine"].startswith("unmosaic.cjk_")

    # Q5 randomized perturbation breakthrough: unmosaic strictly beats all 3 standalone engines
    q5_um = summary["quadrants"]["Q5_stochastic"]["unmosaic"]["exact_char_acc"]
    for name in ("unpixel", "mosaic-lens", "wechat-mosaic"):
        other = summary["quadrants"]["Q5_stochastic"][name].get("exact_char_acc", 0.0)
        assert q5_um > other, f"Q5 unmosaic ({q5_um}) did not beat {name} ({other})"

    # Multi-frame M=3 >= M=1
    mf = summary["quadrants"]["Q5_stochastic"]["multiframe_check"]
    assert mf["m3_acc"] >= mf["m1_acc"]

    # Q6 tie honesty >= 0.90
    assert summary["quadrants"]["Q6_ties_and_noise"]["unmosaic"]["tie_honesty"] >= 0.90
