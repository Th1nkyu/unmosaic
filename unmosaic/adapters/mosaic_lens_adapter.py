"""Subprocess wrapper around engines/mosaic-lens/python/mosaic_lens.py."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from unmosaic.paths import CACHE_DIR, MOSAIC_LENS_DIR, VENV_PYTHON, utf8_env


def run_mosaic_lens(
    image_path: Path,
    *,
    font: Path,
    size: int | float,
    x: float,
    baseline: float,
    advance: float,
    count: int,
    block: float,
    row: int = 0,
    rows: int = 2,
    origin: tuple[float, float] = (0.0, 0.0),
    offset: tuple[float, float] = (0.5, 0.5),
    radius: int = 1,
    alphabet_name: str | None = "han",
    fg: int = 0,
    bg: int = 255,
    compare: list[str] | None = None,
    margin: float = 0.0,
    top: int = 12,
    ties: bool = True,
    evidence: bool = False,
    use_cache: bool = True,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Run mosaic_lens.py with verified CLI flags and return normalized dict."""
    script = MOSAIC_LENS_DIR / "python" / "mosaic_lens.py"
    if not script.is_file():
        return {"ok": False, "best_text": "", "honest_text": "", "positions": [], "sentences": [], "variants": [], "best_grid_rmse": 999.0, "raw": {}, "error": f"Missing script: {script}"}

    py = str(VENV_PYTHON if VENV_PYTHON.is_file() else "python")
    cmd = [
        py,
        str(script),
        str(image_path),
        "--font", str(font),
        "--size", str(int(round(size))),
        "--block", str(int(round(block))),
        "--origin", str(int(round(origin[0]))), str(int(round(origin[1]))),
        "--offset", str(float(offset[0])), str(float(offset[1])),
        "--row", str(int(row)),
        "--rows", str(int(rows)),
        "--x", str(float(x)),
        "--baseline", str(int(round(baseline))),
        "--advance", str(float(advance)),
        "--count", str(int(count)),
        "--fg", str(int(fg)),
        "--bg", str(int(bg)),
        "--radius", str(int(radius)),
        "--top", str(int(top)),
        "--margin", str(float(margin)),
        "--json",
        "--compact",
    ]
    if alphabet_name in ("mixed", "ascii", "numeric", "han", "hans", "hant"):
        cmd += ["--alphabet", alphabet_name]
    if ties:
        cmd.append("--ties")
    if evidence:
        cmd.append("--evidence")
    if use_cache:
        cache_dir = CACHE_DIR / "mosaic_lens"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cmd += ["--cache", str(cache_dir)]
    if compare:
        for s in compare:
            cmd += ["--compare", s]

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
        return {"ok": False, "best_text": "", "honest_text": "", "positions": [], "sentences": [], "variants": [], "best_grid_rmse": 999.0, "raw": {}, "error": str(exc)}

    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ok": False, "best_text": "", "honest_text": "", "positions": [], "sentences": [], "variants": [], "best_grid_rmse": 999.0, "raw": {}, "error": proc.stderr.strip() or proc.stdout.strip()[:240] or f"exit {proc.returncode}"}

    try:
        raw = json.loads(proc.stdout)
    except Exception as exc:
        return {"ok": False, "best_text": "", "honest_text": "", "positions": [], "sentences": [], "variants": [], "best_grid_rmse": 999.0, "raw": {}, "error": f"{exc}; stdout={proc.stdout[:240]}"}

    positions = raw.get("positions", [])
    best_chars = []
    honest_chars = []
    for pos in positions:
        top_list = pos.get("top", [])
        ch = top_list[0]["char"] if top_list else "□"
        best_chars.append(ch)
        if int(pos.get("tied_best", 1)) > 1:
            honest_chars.append("□")
        else:
            honest_chars.append(ch)

    return {
        "ok": True,
        "best_text": "".join(best_chars),
        "honest_text": "".join(honest_chars),
        "positions": positions,
        "sentences": raw.get("sentences", []),
        "variants": raw.get("variants", []),
        "best_grid_rmse": float(raw.get("best_grid_rmse", 999.0)),
        "raw": raw,
        "error": None,
    }
