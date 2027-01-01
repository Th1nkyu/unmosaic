"""Slim subprocess wrappers for upstream benchmark comparisons (unpixel / wechat-mosaic / mosaic-lens)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from unmosaic.paths import CACHE_DIR, MOSAIC_LENS_DIR, UNPIXEL_BIN, VENV_PYTHON, WECHAT_MOSAIC_DIR, utf8_env


def _run_json(cmd: list[str], timeout: float) -> tuple[Any | None, str | None]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=utf8_env(), timeout=timeout)
    except Exception as exc:
        return None, str(exc)
    if not proc.stdout.strip():
        return None, proc.stderr.strip() or f"exit {proc.returncode}"
    start = proc.stdout.find("{")
    if start < 0:
        start = proc.stdout.find("[")
    if start < 0:
        return None, f"No JSON in stdout: {proc.stdout[:200]!r}"
    try:
        obj, _ = json.JSONDecoder().raw_decode(proc.stdout[start:])
        return obj, None
    except Exception as exc:
        return None, f"{exc}; stderr={proc.stderr.strip()[:200]}"


def run_unpixel(
    image_path: Path, *, redaction: str = "auto", decoder: str = "default", auto: bool = False,
    font: Path | None = None, font_size: float | None = None, block_size: int | None = None,
    charset: str | None = None, charset_preset: str | None = None, prefix: str | None = None,
    visible_text: str | None = None, visible_region: str | None = None, frames: list[Path] | None = None,
    rectify: str | None = None, gamma: str | None = None, top: int = 10, timeout: float = 60.0,
) -> dict[str, Any]:
    fail = {"ok": False, "best_guess": "", "confidence": 0.0, "best_score": 1.0, "total_score": 1.0, "top": []}
    if not UNPIXEL_BIN.is_file():
        return {**fail, "raw": {}, "error": f"Missing binary: {UNPIXEL_BIN}"}
    cmd = [str(UNPIXEL_BIN), "--format", "json", "--top", str(int(top))]
    if redaction and redaction != "auto":
        cmd += ["--redaction", redaction]
    if decoder and decoder != "default":
        cmd += ["--decoder", decoder]
    if auto:
        cmd += ["--auto-crop", "--auto-colorspace", "--auto-calibrate"]
    for flag, val in (("--font", font), ("--font-size", font_size), ("--charset", charset), ("--prefix", prefix), ("--rectify", rectify)):
        if val is not None and val != "":
            cmd += [flag, str(val)]
    if block_size is not None and block_size > 0:
        cmd += ["--block-size", str(int(block_size))]
    if not charset and charset_preset:
        cmd += ["--charset-preset", charset_preset]
    if visible_text and visible_region:
        cmd += ["--visible-text", visible_text, "--visible-region", visible_region]
    for f in frames or ():
        cmd += ["--frame", str(f)]
    if gamma in ("linear", "srgb"):
        cmd += ["--gamma", gamma]
    cmd.append(str(image_path))
    raw, err = _run_json(cmd, timeout)
    if err or not isinstance(raw, dict):
        return {**fail, "raw": {}, "error": err or "Expected JSON object"}
    return {
        "ok": True,
        "best_guess": str(raw.get("best_guess", "")),
        "confidence": float(raw.get("confidence", 0.0)),
        "best_score": float(raw.get("best_score", raw.get("total_score", 1.0))),
        "total_score": float(raw.get("total_score", 1.0)),
        "trustworthy": bool(raw.get("trustworthy", False)),
        "top": raw.get("top", []),
        "font": raw.get("font", ""),
        "offset": raw.get("offset", {"x": 0, "y": 0}),
        "raw": raw,
        "error": None,
    }


def run_wechat_mosaic(
    image_path: Path, *, mode: str = "auto", rect: tuple[int, int, int, int] | None = None,
    block: float | None = None, block_y: int | None = None, font_size: int | None = None,
    count: int | None = None, terms: list[str] | None = None, font: Path | None = None, timeout: float = 60.0,
) -> dict[str, Any]:
    script = WECHAT_MOSAIC_DIR / "scripts" / "recognize.py"
    if not script.is_file():
        return {"ok": False, "rows": [], "raw": {}, "error": f"Missing script: {script}"}
    cmd = [str(VENV_PYTHON if VENV_PYTHON.is_file() else "python"), "-B", str(script), "--mode", mode]
    if rect is not None:
        cmd += ["--rect", ",".join(str(int(v)) for v in rect)]
    if block is not None and block > 0:
        cmd += ["--block", str(block)]
    if block_y is not None and block_y > 0:
        cmd += ["--block-y", str(int(block_y))]
    if font_size is not None:
        cmd += ["--font-size", str(int(font_size))]
    if count is not None and count > 0:
        cmd += ["--count", str(int(count))]
    for t in terms or ():
        cmd += ["--term", t]
    if font is not None:
        cmd += ["--font", str(font)]
    cmd.append(str(image_path))
    parsed, err = _run_json(cmd, timeout)
    item = parsed[0] if isinstance(parsed, list) and parsed else parsed
    if err or not isinstance(item, dict):
        return {"ok": False, "rows": [], "raw": {}, "error": err or "Unexpected JSON format"}
    if "error" in item and not item.get("rows"):
        return {"ok": False, "rows": [], "raw": item, "error": str(item["error"])}
    return {"ok": True, "rows": item.get("rows", []), "width": item.get("width"), "height": item.get("height"), "version": item.get("version"), "raw": item, "error": None}


def run_mosaic_lens(
    image_path: Path, *, font: Path, size: int | float, x: float, baseline: float, advance: float,
    count: int, block: float, row: int = 0, rows: int = 2, origin: tuple[float, float] = (0.0, 0.0),
    offset: tuple[float, float] = (0.5, 0.5), radius: int = 1, alphabet_name: str | None = "han",
    fg: int = 0, bg: int = 255, compare: list[str] | None = None, margin: float = 0.0,
    top: int = 12, ties: bool = True, evidence: bool = False, use_cache: bool = True, timeout: float = 60.0,
) -> dict[str, Any]:
    fail = {"ok": False, "best_text": "", "honest_text": "", "positions": [], "sentences": [], "variants": [], "best_grid_rmse": 999.0}
    script = MOSAIC_LENS_DIR / "python" / "mosaic_lens.py"
    if not script.is_file():
        return {**fail, "raw": {}, "error": f"Missing script: {script}"}
    cmd = [
        str(VENV_PYTHON if VENV_PYTHON.is_file() else "python"), str(script), str(image_path),
        "--font", str(font), "--size", str(int(round(size))), "--block", str(int(round(block))),
        "--origin", str(int(round(origin[0]))), str(int(round(origin[1]))),
        "--offset", str(float(offset[0])), str(float(offset[1])),
        "--row", str(int(row)), "--rows", str(int(rows)),
        "--x", str(float(x)), "--baseline", str(int(round(baseline))), "--advance", str(float(advance)),
        "--count", str(int(count)), "--fg", str(int(fg)), "--bg", str(int(bg)),
        "--radius", str(int(radius)), "--top", str(int(top)), "--margin", str(float(margin)),
        "--json", "--compact",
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
    for s in compare or ():
        cmd += ["--compare", s]
    raw, err = _run_json(cmd, timeout)
    if err or not isinstance(raw, dict):
        return {**fail, "raw": {}, "error": err or "Expected JSON object"}
    positions = raw.get("positions", [])
    best_ch = [p["top"][0]["char"] if p.get("top") else "□" for p in positions]
    honest_ch = ["□" if int(p.get("tied_best", 1)) > 1 else c for p, c in zip(positions, best_ch)]
    return {
        "ok": True, "best_text": "".join(best_ch), "honest_text": "".join(honest_ch),
        "positions": positions, "sentences": raw.get("sentences", []), "variants": raw.get("variants", []),
        "best_grid_rmse": float(raw.get("best_grid_rmse", 999.0)), "raw": raw, "error": None,
    }
