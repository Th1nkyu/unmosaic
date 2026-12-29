"""Subprocess wrapper around engines/wechat-mosaic/scripts/recognize.py."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from unmosaic.paths import VENV_PYTHON, WECHAT_MOSAIC_DIR, utf8_env


def run_wechat_mosaic(
    image_path: Path,
    *,
    mode: str = "auto",
    rect: tuple[int, int, int, int] | None = None,
    block: float | None = None,
    block_y: int | None = None,
    font_size: int | None = None,
    count: int | None = None,
    terms: list[str] | None = None,
    font: Path | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Run wechat-mosaic recognize.py and normalize its JSON output."""
    script = WECHAT_MOSAIC_DIR / "scripts" / "recognize.py"
    if not script.is_file():
        return {"ok": False, "rows": [], "raw": {}, "error": f"Missing script: {script}"}

    py = str(VENV_PYTHON if VENV_PYTHON.is_file() else "python")
    cmd = [py, "-B", str(script), "--mode", mode]
    if rect is not None:
        x, y, w, h = rect
        cmd += ["--rect", f"{int(x)},{int(y)},{int(w)},{int(h)}"]
    if block is not None and block > 0:
        cmd += ["--block", str(block)]
    if block_y is not None and block_y > 0:
        cmd += ["--block-y", str(int(block_y))]
    if font_size is not None:
        cmd += ["--font-size", str(int(font_size))]
    if count is not None and count > 0:
        cmd += ["--count", str(int(count))]
    if terms:
        for t in terms:
            cmd += ["--term", t]
    if font is not None:
        cmd += ["--font", str(font)]
    cmd.append(str(image_path))

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=utf8_env(),
            timeout=timeout,
        )
    except Exception as exc:
        return {"ok": False, "rows": [], "raw": {}, "error": str(exc)}

    if not proc.stdout.strip():
        return {"ok": False, "rows": [], "raw": {}, "error": proc.stderr.strip() or f"exit {proc.returncode}"}

    try:
        parsed = json.loads(proc.stdout)
        item = parsed[0] if isinstance(parsed, list) and parsed else parsed
        if not isinstance(item, dict):
            raise ValueError("Unexpected JSON format from wechat-mosaic")
    except Exception as exc:
        return {"ok": False, "rows": [], "raw": {}, "error": f"{exc}; stderr={proc.stderr.strip()[:240]}"}

    if "error" in item and not item.get("rows"):
        return {"ok": False, "rows": [], "raw": item, "error": str(item["error"])}

    return {
        "ok": True,
        "rows": item.get("rows", []),
        "width": item.get("width"),
        "height": item.get("height"),
        "version": item.get("version"),
        "raw": item,
        "error": None,
    }
