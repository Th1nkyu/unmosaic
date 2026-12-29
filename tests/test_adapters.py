import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from unmosaic.adapters import run_mosaic_lens, run_unpixel, run_wechat_mosaic
from unmosaic.kernel import apply_forward
from unmosaic.paths import UNPIXEL_DIR, WECHAT_MOSAIC_DIR, resolve_font
from unmosaic.raster import render_line
from unmosaic.schema import DegradationSpec


def test_wechat_adapter_recovers_green_bubble():
    img = WECHAT_MOSAIC_DIR / "tests" / "green.png"
    res = run_wechat_mosaic(img)
    assert res["ok"] is True, res.get("error")
    assert len(res["rows"]) >= 1
    assert res["rows"][0]["text"] == "明天去公园"


def test_unpixel_adapter_recovers_fixture():
    img = UNPIXEL_DIR / "testdata" / "fixtures" / "text_hello.png"
    res = run_unpixel(img, redaction="mosaic", block_size=8)
    assert res["ok"] is True, res.get("error")
    assert res["best_guess"] == "hello"
    assert res["best_score"] == 0.0


def test_mosaic_lens_adapter_recovers_point_sample_and_reports_ties(tmp_path: Path):
    font = resolve_font("zh")
    text = "明天"
    img = render_line(
        text, font, size=48, width=160, height=80, x=16.0, baseline=60.0, advance=50.0, fg=0, bg=255, backend="freetype"
    )
    spec = DegradationSpec(kind="point_sample", block_x=20, block_y=20, sample_dx=0.5, sample_dy=0.5)
    mos = apply_forward(img, spec)
    p = tmp_path / "测试 截图.png"
    Image.fromarray(np.clip(mos, 0, 255).astype(np.uint8)).save(p)

    res = run_mosaic_lens(
        p,
        font=font,
        size=48,
        x=16.0,
        baseline=60.0,
        advance=50.0,
        count=2,
        block=20,
        row=0,
        rows=4,
        offset=(10.0, 10.0),
        alphabet_name="han",
    )
    assert res["ok"] is True, res.get("error")
    assert len(res["positions"]) == 2
    assert "tied_best" in res["positions"][0]
    # Ground truth must appear at or near the top candidates
    assert any(c["char"] == "明" for c in res["positions"][0]["top"])


def test_wechat_adapter_handles_chinese_space_filename(tmp_path: Path):
    src = WECHAT_MOSAIC_DIR / "tests" / "green.png"
    dst = tmp_path / "微信 测试 截图.png"
    shutil.copy2(src, dst)
    res = run_wechat_mosaic(dst)
    assert res["ok"] is True, res.get("error")
    assert res["rows"][0]["text"] == "明天去公园"
