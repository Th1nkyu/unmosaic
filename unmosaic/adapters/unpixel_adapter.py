"""Subprocess wrapper around compiled bin/unpixel.exe."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from unmosaic.paths import UNPIXEL_BIN, utf8_env


def _extract_json(text: str) -> dict[str, Any]:
    start = text.find("{")
    if start < 0:
        raise ValueError(f"No JSON object in unpixel stdout: {text[:240]!r}")
    # Use raw_decode to safely ignore any trailing non-JSON diagnostic lines.
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object from unpixel")
    return obj


def run_unpixel(
    image_path: Path,
    *,
    redaction: str = "auto",
    decoder: str = "default",
    auto: bool = False,
    font: Path | None = None,
    font_size: float | None = None,
    block_size: int | None = None,
    charset: str | None = None,
    charset_preset: str | None = None,
    prefix: str | None = None,
    visible_text: str | None = None,
    visible_region: str | None = None,
    frames: list[Path] | None = None,
    rectify: str | None = None,
    gamma: str | None = None,
    top: int = 10,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Run bin/unpixel.exe with --format json and normalize the response."""
    if not UNPIXEL_BIN.is_file():
        return {"ok": False, "best_guess": "", "confidence": 0.0, "best_score": 1.0, "total_score": 1.0, "top": [], "raw": {}, "error": f"Missing binary: {UNPIXEL_BIN}"}

    cmd = [str(UNPIXEL_BIN), "--format", "json", "--top", str(int(top))]
    if redaction and redaction != "auto":
        cmd += ["--redaction", redaction]
    if decoder and decoder != "default":
        cmd += ["--decoder", decoder]
    if auto:
        cmd += ["--auto-crop", "--auto-colorspace", "--auto-calibrate"]
    if font is not None:
        cmd += ["--font", str(font)]
    if font_size is not None:
        cmd += ["--font-size", str(font_size)]
    if block_size is not None and block_size > 0:
        cmd += ["--block-size", str(int(block_size))]
    if charset is not None:
        cmd += ["--charset", charset]
    elif charset_preset is not None:
        cmd += ["--charset-preset", charset_preset]
    if prefix:
        cmd += ["--prefix", prefix]
    if visible_text and visible_region:
        cmd += ["--visible-text", visible_text, "--visible-region", visible_region]
    if frames:
        for f in frames:
            cmd += ["--frame", str(f)]
    if rectify:
        cmd += ["--rectify", rectify]
    if gamma in ("linear", "srgb"):
        cmd += ["--gamma", gamma]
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
        return {"ok": False, "best_guess": "", "confidence": 0.0, "best_score": 1.0, "total_score": 1.0, "top": [], "raw": {}, "error": str(exc)}

    if not proc.stdout.strip():
        return {"ok": False, "best_guess": "", "confidence": 0.0, "best_score": 1.0, "total_score": 1.0, "top": [], "raw": {}, "error": proc.stderr.strip() or f"exit {proc.returncode}"}

    try:
        raw = _extract_json(proc.stdout)
    except Exception as exc:
        return {"ok": False, "best_guess": "", "confidence": 0.0, "best_score": 1.0, "total_score": 1.0, "top": [], "raw": {}, "error": f"{exc}; stderr={proc.stderr.strip()[:240]}"}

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
