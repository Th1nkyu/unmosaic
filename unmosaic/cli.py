"""Unified CLI entry point: unmosaic solve | verify | detect | bench | check."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

from unmosaic.detect import detect_regions
from unmosaic.paths import (
    ENGINES_DIR,
    LOCAL_FONTS_DIR,
    MOSAIC_LENS_DIR,
    UNPIXEL_BIN,
    UNPIXEL_MCP_BIN,
    WECHAT_MOSAIC_DIR,
    list_proportional_fonts,
    resolve_font,
)
from unmosaic.pipeline import solve, verify
from unmosaic.schema import UnmosaicReport


def _parse_rect(val: str | None) -> tuple[int, int, int, int] | None:
    if not val:
        return None
    parts = [p.strip() for p in val.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--rect must be X,Y,W,H, got {val!r}")
    return (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))


def _print_report_text(report: UnmosaicReport) -> None:
    print(f"=== unmosaic ({report.mode}) ===")
    for r in report.regions:
        print(f"[Region #{r.region_id}] box=({r.box.x},{r.box.y},{r.box.w},{r.box.h}) mode={r.spec.kind} engine={r.engine}")
        print(f"  best_text     : {r.best_text}")
        print(f"  phys_only_text: {r.phys_only_text}")
        print(f"  honest_text   : {r.honest_text}")
        ll = f", log_lik={r.metrics.log_likelihood:.3f}" if r.metrics.log_likelihood is not None else ""
        print(f"  metrics       : rmse={r.metrics.rmse:.4f}, mae={r.metrics.mae:.4f}, max={r.metrics.max_err:.4f}{ll}")
        if r.escalated_to_stochastic:
            print("  note          : auto-escalated to probabilistic solver")
        if r.alt_script_hypothesis:
            print(f"  alt_script    : {r.alt_script_hypothesis.text} ({r.alt_script_hypothesis.engine}, score={r.alt_script_hypothesis.score})")
        if r.variants:
            v_str = ", ".join(f"{v['char']}({v['simplified'] or v['traditional']})" for v in r.variants[:8])
            print(f"  variants      : {v_str}")
        if r.positions:
            unc = [p for p in r.positions if p.is_uncertain]
            if unc:
                detail = "; ".join(
                    f"#{p.index + 1}:{p.best_char} tied={p.tied_best} cred={''.join(p.credible_set_95[:6])}"
                    for p in unc[:8]
                )
                print(f"  uncertain     : {detail}")
        if r.candidates and report.mode == "verify":
            for i, c in enumerate(r.candidates[:8], 1):
                unit = "ll" if c.is_log_lik else "rmse"
                print(f"    {i}. {c.text}  ({unit}={c.score:.4f})")
    if report.diff_image:
        print(f"diff_image: {report.diff_image}")
    for note in report.notes:
        print(f"note: {note}")


def _cmd_check() -> int:
    checks: list[tuple[str, bool, str]] = []
    checks.append(("bin/unpixel.exe", UNPIXEL_BIN.is_file(), str(UNPIXEL_BIN)))
    checks.append(("bin/unpixel-mcp.exe", UNPIXEL_MCP_BIN.is_file(), str(UNPIXEL_MCP_BIN)))
    checks.append(("engines/unpixel", (ENGINES_DIR / "unpixel").is_dir(), str(ENGINES_DIR / "unpixel")))
    checks.append(("engines/mosaic-lens", (MOSAIC_LENS_DIR / "python" / "mosaic_lens.py").is_file(), str(MOSAIC_LENS_DIR)))
    checks.append(("engines/wechat-mosaic", (WECHAT_MOSAIC_DIR / "scripts" / "recognize.py").is_file(), str(WECHAT_MOSAIC_DIR)))
    node_path = shutil.which("node")
    checks.append(("node", node_path is not None, node_path or "missing"))
    for mod in ("PIL", "numpy", "freetype", "fontTools"):
        spec = importlib.util.find_spec(mod)
        checks.append((f"python:{mod}", spec is not None, "ok" if spec is not None else "missing"))
    for lang in ("zh", "en"):
        try:
            fp = resolve_font(lang)
            checks.append((f"font:{lang}", True, str(fp)))
        except FileNotFoundError as exc:
            checks.append((f"font:{lang}", False, str(exc)))
    prop_fonts = list_proportional_fonts("0123456789abcdef")
    local_root = LOCAL_FONTS_DIR.resolve() if LOCAL_FONTS_DIR.is_dir() else None
    n_local = sum(1 for fp in prop_fonts if local_root is not None and fp.parent == local_root)
    checks.append(("fonts:proportional", len(prop_fonts) > 0, f"{len(prop_fonts)} total ({n_local} local, {len(prop_fonts) - n_local} system/user)"))
    from unmosaic.native import native_core_info

    checks.append(("native:unmosaic_core", True, native_core_info()))

    all_ok = True
    for name, ok, info in checks:
        status = "OK  " if ok else "FAIL"
        print(f"[{status}] {name:24s} {info}")
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="unmosaic",
        description="Unified probabilistic text de-redaction operator (unpixel + mosaic-lens + wechat-mosaic).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    ps = sub.add_parser("solve", help="Detect, decode, verify, and calibrate redacted text.")
    ps.add_argument("image", type=Path)
    ps.add_argument("--frame", action="append", type=Path, default=[], help="Additional frame(s) for multi-frame fusion.")
    ps.add_argument("--lang", choices=("auto", "zh", "en", "mixed"), default="auto")
    ps.add_argument(
        "--mode",
        choices=("auto", "mosaic", "blur", "mean_srgb", "mean_linear", "point_sample", "stochastic_point", "jittered_mean", "pixel_scatter", "red"),
        default="auto",
    )
    ps.add_argument("--font", type=Path, default=None)
    ps.add_argument("--size", type=int, default=None)
    ps.add_argument("--block", type=float, default=None)
    ps.add_argument("--sigma", type=float, default=None)
    ps.add_argument("--jitter", type=float, default=None)
    ps.add_argument("--scatter", type=int, default=None)
    ps.add_argument("--noise-std", type=float, default=None)
    ps.add_argument("--rect", default=None, help="X,Y,W,H crop box.")
    ps.add_argument("--count", type=int, default=None)
    ps.add_argument("--x", type=float, default=None)
    ps.add_argument("--baseline", type=float, default=None)
    ps.add_argument("--advance", type=float, default=None)
    ps.add_argument("--alphabet", default="common")
    ps.add_argument("--charset", default=None, help="Explicit character set for proportional/unpixel solving, e.g. 0123456789abcdef.")
    ps.add_argument("--subseq", default="", help="Require decoded text to contain this subsequence.")
    ps.add_argument("--not-substr", default="", help="Forbid decoded text from containing this contiguous substring.")
    ps.add_argument("--extra", default="")
    ps.add_argument("--prefix", default="")
    ps.add_argument("--suffix", default="")
    ps.add_argument("--rectify", default=None)
    ps.add_argument("--compare", action="append", default=[])
    ps.add_argument("--margin", type=float, default=0.0)
    ps.add_argument("--min-gap", type=float, default=0.5)
    ps.add_argument("--lm-weight", type=float, default=None, help="Language prior weight (auto: 0.0 for hex/digits, 0.2 otherwise).")
    ps.add_argument("--lm-url", default=None, help="Optional OpenAI-compatible LM base URL for sentence rescoring.")
    ps.add_argument("--lm-model", default=None, help="Optional LM model name for --lm-url.")
    ps.add_argument("--phys-gate", type=float, default=None, help="Override hard physical residual gate before LM rescoring.")
    ps.add_argument("--no-native", action="store_true", help="Disable Rust native DLL and force pure-NumPy fallback.")
    ps.add_argument("--scan-all", action="store_true")
    ps.add_argument("--backend", choices=("freetype", "directwrite", "pillow"), default="freetype")
    ps.add_argument("--diff", type=Path, default=None)
    ps.add_argument("--format", choices=("text", "json"), default="text")

    pv = sub.add_parser("verify", help="Re-render and re-degrade candidate strings under unified kernel F_theta / P_theta.")
    pv.add_argument("image", type=Path)
    pv.add_argument("--compare", action="append", required=True, help="Candidate text to verify (repeatable).")
    pv.add_argument(
        "--mode",
        choices=("auto", "mosaic", "blur", "gaussian_blur", "mean_srgb", "mean_linear", "point_sample", "stochastic_point", "jittered_mean", "pixel_scatter"),
        default="auto",
    )
    pv.add_argument("--font", type=Path, default=None)
    pv.add_argument("--size", type=int, default=None)
    pv.add_argument("--block", type=float, default=None)
    pv.add_argument("--sigma", type=float, default=None)
    pv.add_argument("--jitter", type=float, default=None)
    pv.add_argument("--scatter", type=int, default=None)
    pv.add_argument("--noise-std", type=float, default=None)
    pv.add_argument("--rect", default=None)
    pv.add_argument("--x", type=float, default=None)
    pv.add_argument("--baseline", type=float, default=None)
    pv.add_argument("--advance", type=float, default=None)
    pv.add_argument("--sampling-dx", type=float, default=0.0)
    pv.add_argument("--sampling-dy", type=float, default=0.0)
    pv.add_argument("--backend", choices=("freetype", "directwrite", "pillow"), default="freetype")
    pv.add_argument("--margin", type=float, default=0.0)
    pv.add_argument("--diff", type=Path, default=None)
    pv.add_argument("--format", choices=("text", "json"), default="text")

    pd = sub.add_parser("detect", help="Detect redaction regions and degradation parameters.")
    pd.add_argument("image", type=Path)
    pd.add_argument("--rect", default=None)
    pd.add_argument("--scan-all", action="store_true")
    pd.add_argument("--format", choices=("text", "json"), default="text")

    pb = sub.add_parser("bench", help="Run the 6-quadrant anti-inverse-crime benchmark suite.")
    pb.add_argument("--quick", action="store_true")
    pb.add_argument("--out", type=Path, default=None)

    sub.add_parser("check", help="Verify local binaries, Python deps, Node, fonts, and upstream clones.")
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    args = _build_parser().parse_args(argv)

    if args.command == "check":
        return _cmd_check()

    if args.command == "detect":
        regions = detect_regions(args.image, rect=_parse_rect(args.rect), scan_all=args.scan_all)
        payload = {
            "image": str(args.image),
            "regions": [
                {
                    "box": box.to_dict(),
                    "spec": spec.to_dict(),
                    "matched_bubble": bool(meta.get("text")),
                    "wechat_status": meta.get("status"),
                }
                for box, spec, meta in regions
            ],
        }
        if args.format == "json":
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            for i, item in enumerate(payload["regions"], 1):
                b = item["box"]
                s = item["spec"]
                print(f"[Region #{i}] box=({b['x']},{b['y']},{b['w']},{b['h']}) kind={s['kind']} block=({s['block_x']},{s['block_y']}) sigma={s['sigma_x']} bubble={item['matched_bubble']}")
        return 0

    if args.command == "verify":
        rep = verify(
            args.image,
            args.compare,
            mode=args.mode,
            font=args.font,
            size=args.size,
            block=args.block,
            sigma=args.sigma,
            jitter=args.jitter,
            scatter=args.scatter,
            noise_std=args.noise_std,
            rect=_parse_rect(args.rect),
            x=args.x,
            baseline=args.baseline,
            advance=args.advance,
            sampling_dx=args.sampling_dx,
            sampling_dy=args.sampling_dy,
            backend=args.backend,
            margin=args.margin,
            diff_out=args.diff,
        )
        print(rep.to_json() if args.format == "json" else "", end="")
        if args.format == "text":
            _print_report_text(rep)
        return 0

    if args.command == "solve":
        rep = solve(
            [args.image, *args.frame],
            lang=args.lang,
            mode=args.mode,
            font=args.font,
            size=args.size,
            block=args.block,
            sigma=args.sigma,
            jitter=args.jitter,
            scatter=args.scatter,
            noise_std=args.noise_std,
            rect=_parse_rect(args.rect),
            count=args.count,
            x=args.x,
            baseline=args.baseline,
            advance=args.advance,
            alphabet=args.alphabet,
            extra_chars=args.extra,
            prefix=args.prefix,
            suffix=args.suffix,
            charset=args.charset,
            subseq=args.subseq,
            not_substr=args.not_substr,
            rectify=args.rectify,
            compare=args.compare or None,
            margin=args.margin,
            min_gap=args.min_gap,
            diff_out=args.diff,
            scan_all=args.scan_all,
            lm_weight=args.lm_weight,
            lm_url=args.lm_url,
            lm_model=args.lm_model,
            phys_gate=args.phys_gate,
            no_native=args.no_native,
            backend=args.backend,
        )
        print(rep.to_json() if args.format == "json" else "", end="")
        if args.format == "text":
            _print_report_text(rep)
        return 0

    if args.command == "bench":
        from unmosaic.bench import run_benchmark

        run_benchmark(quick=args.quick, out_path=args.out)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
