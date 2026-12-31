"""Offline builder for the zero-dependency Rust cdylib native core."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "native" / "unmosaic_core" / "Cargo.toml"
BUILT_DLL = ROOT / "native" / "unmosaic_core" / "target" / "release" / "unmosaic_core.dll"
DEST_DLL = ROOT / "bin" / "unmosaic_core.dll"


def build() -> Path:
    cmd = ["cargo", "build", "--release", "--offline", "--manifest-path", str(MANIFEST)]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        # Retry once without --offline only if cargo reports no lockfile cache flag issue (still zero deps!)
        if "offline" in (proc.stderr or "").lower():
            proc = subprocess.run(
                ["cargo", "build", "--release", "--manifest-path", str(MANIFEST)],
                cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
    if proc.returncode != 0:
        raise RuntimeError(f"cargo build failed (exit {proc.returncode}):\n{proc.stderr}")
    if not BUILT_DLL.is_file():
        raise FileNotFoundError(f"Expected built DLL at {BUILT_DLL}")

    DEST_DLL.parent.mkdir(parents=True, exist_ok=True)
    # Clean up stale .bak files left from earlier locked Windows DLL swaps
    for old_bak in DEST_DLL.parent.glob("unmosaic_core.dll.*.bak"):
        try:
            old_bak.unlink()
        except OSError:
            pass

    staging = DEST_DLL.with_suffix(".dll.new")
    shutil.copy2(BUILT_DLL, staging)
    try:
        os.replace(staging, DEST_DLL)
    except PermissionError:
        bak = DEST_DLL.with_name(f"unmosaic_core.dll.{int(time.time())}.bak")
        os.replace(DEST_DLL, bak)
        os.replace(staging, DEST_DLL)
    return DEST_DLL


if __name__ == "__main__":
    try:
        out = build()
        print(f"Built {out} ({out.stat().st_size:,} bytes)")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
