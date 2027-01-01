"""Unified CLI entry point: unmosaic solve | verify | detect | bench | check."""

from __future__ import annotations

import argparse, importlib.util, json, shutil, sys
from pathlib import Path

from unmosaic.detect import detect_regions
from unmosaic.paths import ENGINES_DIR, LOCAL_FONTS_DIR, MOSAIC_LENS_DIR, UNPIXEL_BIN, UNPIXEL_MCP_BIN, WECHAT_MOSAIC_DIR, list_proportional_fonts, resolve_font
from unmosaic.pipeline import solve, verify
from unmosaic.schema import BLUR_KINDS, UnmosaicReport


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
        ll = f", log_lik={r.metrics.log_likelihood:.3f}" if r.metrics.log_likelihood is not None else ""
        print(f"[Region #{r.region_id}] box=({r.box.x},{r.box.y},{r.box.w},{r.box.h}) mode={r.spec.kind} engine={r.engine}")
        print(f"  best_text     : {r.best_text}\n  phys_only_text: {r.phys_only_text}\n  honest_text   : {r.honest_text}")
        print(f"  metrics       : rmse={r.metrics.rmse:.4f}, mae={r.metrics.mae:.4f}, max={r.metrics.max_err:.4f}{ll}")
        if r.escalated_to_stochastic:
            print("  note          : auto-escalated to probabilistic solver")
        if r.alt_script_hypothesis:
            print(f"  alt_script    : {r.alt_script_hypothesis.text} ({r.alt_script_hypothesis.engine}, score={r.alt_script_hypothesis.score})")
        if r.variants:
            print("  variants      : " + ", ".join(f"{v['char']}({v['simplified'] or v['traditional']})" for v in r.variants[:8]))
        unc = [p for p in r.positions if p.is_uncertain] if r.positions else []
        if unc:
            print("  uncertain     : " + "; ".join(f"#{p.index + 1}:{p.best_char} tied={p.tied_best} cred={''.join(p.credible_set_95[:6])}" for p in unc[:8]))
        if r.candidates and report.mode == "verify":
            for i, c in enumerate(r.candidates[:8], 1):
                print(f"    {i}. {c.text}  ({'ll' if c.is_log_lik else 'rmse'}={c.score:.4f})")
    if report.diff_image:
        print(f"diff_image: {report.diff_image}")
    for note in report.notes:
        print(f"note: {note}")


def _cmd_check() -> int:
    from unmosaic.native import native_core_info
    checks = [
        ("bin/unpixel.exe", UNPIXEL_BIN.is_file(), str(UNPIXEL_BIN)),
        ("bin/unpixel-mcp.exe", UNPIXEL_MCP_BIN.is_file(), str(UNPIXEL_MCP_BIN)),
        ("engines/unpixel", (ENGINES_DIR / "unpixel").is_dir(), str(ENGINES_DIR / "unpixel")),
        ("engines/mosaic-lens", (MOSAIC_LENS_DIR / "python" / "mosaic_lens.py").is_file(), str(MOSAIC_LENS_DIR)),
        ("engines/wechat-mosaic", (WECHAT_MOSAIC_DIR / "scripts" / "recognize.py").is_file(), str(WECHAT_MOSAIC_DIR)),
        ("node", shutil.which("node") is not None, shutil.which("node") or "missing"),
    ]
    for mod in ("PIL", "numpy", "freetype", "fontTools"):
        ok = importlib.util.find_spec(mod) is not None
        checks.append((f"python:{mod}", ok, "ok" if ok else "missing"))
    for lang in ("zh", "en"):
        try:
            checks.append((f"font:{lang}", True, str(resolve_font(lang))))
        except FileNotFoundError as exc:
            checks.append((f"font:{lang}", False, str(exc)))
    prop_fonts = list_proportional_fonts("0123456789abcdef")
    local_root = LOCAL_FONTS_DIR.resolve() if LOCAL_FONTS_DIR.is_dir() else None
    n_local = sum(1 for fp in prop_fonts if local_root is not None and fp.parent == local_root)
    checks.append(("fonts:proportional", len(prop_fonts) > 0, f"{len(prop_fonts)} total ({n_local} local, {len(prop_fonts) - n_local} system/user)"))
    checks.append(("native:unmosaic_core", True, native_core_info()))
    all_ok = True
    for name, ok, info in checks:
        print(f"[{'OK  ' if ok else 'FAIL'}] {name:24s} {info}")
        all_ok &= ok
    return 0 if all_ok else 1


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _add_common_opts(sp: argparse.ArgumentParser, modes: tuple[str, ...]) -> None:
    sp.add_argument("image", type=Path)
    sp.add_argument("--mode", choices=modes, default="auto")
    for flag, tp, df in (("--font", Path, None), ("--size", int, None), ("--block", float, None), ("--sigma", float, None), ("--jitter", float, None), ("--scatter", int, None), ("--noise-std", float, None), ("--rect", str, None), ("--x", float, None), ("--baseline", float, None), ("--advance", float, None), ("--margin", float, 0.0), ("--diff", Path, None)):
        sp.add_argument(flag, type=tp, default=df)
    sp.add_argument("--box-radius", type=_positive_int, help="Sliding mean radius in pixels")
    sp.add_argument("--box-passes", type=_positive_int, help="Number of repeated sliding means")
    sp.add_argument("--backend", choices=("freetype", "directwrite", "pillow"), default="freetype")
    sp.add_argument("--format", choices=("text", "json"), default="text")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="unmosaic", description="Unified probabilistic text de-redaction operator.")
    sub = p.add_subparsers(dest="command", required=True)
    ps = sub.add_parser("solve", help="Detect, decode, verify, and calibrate redacted text.")
    _add_common_opts(ps, ("auto", "mosaic", "blur", *BLUR_KINDS, "mean_srgb", "mean_linear", "point_sample", "stochastic_point", "jittered_mean", "pixel_scatter", "red"))
    ps.add_argument("--frame", action="append", type=Path, default=[])
    ps.add_argument("--lang", choices=("auto", "zh", "en", "mixed"), default="auto")
    ps.add_argument("--count", type=int, default=None)
    ps.add_argument("--alphabet", default="common")
    for flag in ("--charset", "--rectify", "--lm-url", "--lm-model"):
        ps.add_argument(flag, default=None)
    for flag in ("--subseq", "--not-substr", "--extra", "--prefix", "--suffix"):
        ps.add_argument(flag, default="")
    ps.add_argument("--compare", action="append", default=[])
    ps.add_argument("--min-gap", type=float, default=0.5)
    ps.add_argument("--lm-weight", type=float, default=None)
    ps.add_argument("--phys-gate", type=float, default=None)
    ps.add_argument("--cjk-onnx", type=Path, default=None, help="Coarse CJK ONNX model. Screens the S1 charset budget, and on one explicit stochastic_point frame it also drives the joint random-block layout decode.")
    ps.add_argument("--scan-all", action="store_true")
    pv = sub.add_parser("verify", help="Re-render and re-degrade candidate strings.")
    _add_common_opts(pv, ("auto", "mosaic", "blur", *BLUR_KINDS, "mean_srgb", "mean_linear", "point_sample", "stochastic_point", "jittered_mean", "pixel_scatter"))
    pv.add_argument("--compare", action="append", required=True)
    pv.add_argument("--sampling-dx", type=float, default=0.0)
    pv.add_argument("--sampling-dy", type=float, default=0.0)
    pd = sub.add_parser("detect", help="Detect redaction regions and degradation parameters.")
    pd.add_argument("image", type=Path)
    pd.add_argument("--rect", default=None)
    pd.add_argument("--scan-all", action="store_true")
    pd.add_argument("--format", choices=("text", "json"), default="text")
    pb = sub.add_parser("bench", help="Run the 6-quadrant anti-inverse-crime benchmark suite.")
    pb.add_argument("--quick", action="store_true")
    suites = pb.add_mutually_exclusive_group()
    suites.add_argument("--bilingual", action="store_true", help="Measure English and Chinese decoding with unknown grid phase and pitch.")
    suites.add_argument("--perturbations", action="store_true", help="Measure small-font accuracy under contrast, subpixel and block noise changes.")
    pb.add_argument("--out", type=Path, default=None)
    sub.add_parser("check", help="Verify local binaries, Python deps, Node, fonts, and Rust core.")
    return p


def main(argv: list[str] | None = None) -> int:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    args = _build_parser().parse_args(argv)
    if args.command == "check":
        return _cmd_check()
    if args.command == "detect":
        payload = {"image": str(args.image), "regions": [{"box": b.to_dict(), "spec": s.to_dict(), "matched_bubble": bool(m.get("text")), "wechat_status": m.get("status")} for b, s, m in detect_regions(args.image, rect=_parse_rect(args.rect), scan_all=args.scan_all)]}
        if args.format == "json":
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            for i, it in enumerate(payload["regions"], 1):
                b, s = it["box"], it["spec"]
                print(f"[Region #{i}] box=({b['x']},{b['y']},{b['w']},{b['h']}) kind={s['kind']} block=({s['block_x']},{s['block_y']}) sigma={s['sigma_x']} bubble={it['matched_bubble']}")
        return 0
    if args.command == "verify":
        rep = verify(args.image, args.compare, mode=args.mode, font=args.font, size=args.size, block=args.block, sigma=args.sigma, box_radius=args.box_radius, box_passes=args.box_passes, jitter=args.jitter, scatter=args.scatter, noise_std=args.noise_std, rect=_parse_rect(args.rect), x=args.x, baseline=args.baseline, advance=args.advance, sampling_dx=args.sampling_dx, sampling_dy=args.sampling_dy, backend=args.backend, margin=args.margin, diff_out=args.diff)
        print(rep.to_json(), end="") if args.format == "json" else _print_report_text(rep)
        return 0
    if args.command == "solve":
        rep = solve([args.image, *args.frame], lang=args.lang, mode=args.mode, font=args.font, size=args.size, block=args.block, sigma=args.sigma, box_radius=args.box_radius, box_passes=args.box_passes, jitter=args.jitter, scatter=args.scatter, noise_std=args.noise_std, rect=_parse_rect(args.rect), count=args.count, x=args.x, baseline=args.baseline, advance=args.advance, alphabet=args.alphabet, extra_chars=args.extra, prefix=args.prefix, suffix=args.suffix, charset=args.charset, subseq=args.subseq, not_substr=args.not_substr, rectify=args.rectify, compare=args.compare or None, margin=args.margin, min_gap=args.min_gap, diff_out=args.diff, scan_all=args.scan_all, lm_weight=args.lm_weight, lm_url=args.lm_url, lm_model=args.lm_model, phys_gate=args.phys_gate, backend=args.backend, cjk_onnx=args.cjk_onnx)
        print(rep.to_json(), end="") if args.format == "json" else _print_report_text(rep)
        return 0
    if args.command == "bench":
        from unmosaic.bench import run_benchmark, run_bilingual_benchmark, run_perturbation_benchmark
        benchmark = run_perturbation_benchmark if args.perturbations else run_benchmark
        if args.bilingual:
            benchmark = run_bilingual_benchmark
        benchmark(quick=args.quick, out_path=args.out)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
