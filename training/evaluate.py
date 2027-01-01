"""Independent holdout evaluation for the coarse CJK Top-K classifier.

Scoring only calls ``unmosaic.cjk_topk.predict_line``. Every line is drawn here
with Pillow from a fixed seed, exactly one frame per image, and nothing from the
training data or the training code path is reused.

    python training/evaluate.py --freeze
    python training/evaluate.py --measure

Paths default to this checkout plus a sibling ``unmosaic-lab/v6`` tree and can
be overridden with flags or with ``UNMOSAIC_EVAL_ROOT`` and ``UNMOSAIC_MODEL``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from unmosaic.paths import FONTS_DIR  # noqa: E402

LAB_ROOT = REPO_ROOT.parent / "unmosaic-lab" / "v6"
SEED = 20270101
K_VALUES = (1, 32, 64, 128, 256)
SCORE_K = max(K_VALUES)
SIZES = (24, 32, 44)
LINES_PER_STRATUM = 3
SPLIT_MOD = 5
SPLIT_HOLDOUT_TAKE = 3
FILLS = ("mean", "point", "mixed")
STRENGTHS = {"light": (0.07, 0.10), "medium": (0.15, 0.19), "heavy": (0.24, 0.29)}
FONT_DIRS = (REPO_ROOT / "fonts", FONTS_DIR)
ROLE_FONTS = {
    "seen": ("NotoSansCJKsc-Regular.otf", "msyh.ttc"),
    "heldout_pingfang": ("PingFangSC-Regular.otf",),
    "heldout_vivo": ("vivoSans-Regular.ttf", "simsun.ttc"),
}
CORPUS = (
    "今天天气不错我们一起去公园散步吧",
    "楼下新开了一家早餐店味道很好",
    "他昨天下午去图书馆借了两本书",
    "请把窗户关上下雨了外面风很大",
    "我在地铁站等了好久才等到车",
    "妈妈让我晚上回家的时候买点水果",
    "这条路修好以后开车过去快多了",
    "周末想带孩子去郊外看看春天",
    "办公室的空调好像又不太管用了",
    "朋友推荐的那家面馆排队的人很多",
    "公交卡忘记带了我得先回家拿一趟",
    "这道菜要多放一点盐才比较入味",
    "会议改到明天上午十点在三楼",
    "他每天早上都会绕着湖跑两圈",
    "照片洗出来以后感觉颜色有点偏",
    "手机充电器落在会议室桌子上了",
    "这家店的招牌菜其实很一般",
    "外面开始下雪了记得穿厚一点",
    "我们下午三点在门口见面吧",
    "小区的花坛里种满了紫色的花",
    "他把行李放在门口就走了",
    "牛奶快过期了今天得喝完",
    "孩子们在操场上跑来跑去",
    "这个周末天气好适合晒被子",
    "老板说明天不用来上班",
    "她一边走一边看手机差点摔倒",
    "厨房的水龙头好像漏水了",
    "晚上的风有点凉记得加件外套",
    "超市的苹果打折我一口气买了五斤",
    "爷爷喜欢在院子里种一些小菜",
    "这条街晚上很热闹到处都是小吃摊",
    "我把钥匙放在鞋柜上了别忘记",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_of(*parts: object) -> int:
    raw = "|".join(str(part) for part in (SEED,) + parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def resolve_font(role: str, font_dirs: tuple[Path, ...]) -> Path:
    for name in ROLE_FONTS[role]:
        for folder in font_dirs:
            candidate = Path(folder) / name
            if candidate.is_file():
                return candidate
    raise SystemExit(f"no usable font for role {role}, looked for {ROLE_FONTS[role]}")


def render_line(rng: np.random.Generator, font_path: Path, text: str, size: int):
    font = ImageFont.truetype(str(font_path), size)
    widths = [font.getlength(ch) for ch in text]
    sparse = [w for w in widths if w > 0.0]
    if len(sparse) != len(widths) or max(sparse) - min(sparse) > 0.75:
        raise SystemExit(f"{font_path.name} is not full width at {size}px, widths={widths}")
    advance = round(sum(widths) / len(widths), 3)
    ascent, descent = font.getmetrics()
    left = int(rng.integers(16, 30))
    top = int(rng.integers(14, 24))
    right = int(rng.integers(16, 30))
    bottom = int(rng.integers(10, 20))
    width = left + int(round(advance * len(text))) + right
    height = top + ascent + descent + bottom
    canvas = Image.new("L", (width, height), 255)
    ImageDraw.Draw(canvas).text((float(left), float(top + ascent)), text, font=font, fill=0, anchor="ls")
    geometry = {
        "x": float(left),
        "baseline": float(top + ascent),
        "size": float(size),
        "advance": float(advance),
        "ascent": int(ascent),
        "descent": int(descent),
        "canvas": [int(width), int(height)],
    }
    return canvas, geometry


def apply_mosaic(rng, canvas, fill: str, strength: str, geometry: dict):
    pixels = np.array(canvas, dtype=np.uint8)
    height, width = pixels.shape
    size = geometry["size"]
    low, high = STRENGTHS[strength]
    block = max(2, int(round(size * float(rng.uniform(low, high)))))
    pad = int(rng.integers(0, 4))
    left = int(rng.integers(0, 3))
    right = width - int(rng.integers(0, 3))
    top = max(0, int(round(geometry["baseline"] - 0.86 * size)) - pad)
    bottom = min(height, int(round(geometry["baseline"] + 0.22 * size)) + pad)
    for row in range(top, bottom, block):
        for col in range(left, right, block):
            patch = pixels[row : min(row + block, bottom), col : min(col + block, right)]
            if patch.size == 0:
                continue
            point = fill == "point" or (fill == "mixed" and rng.random() < 0.5)
            if point:
                patch[...] = int(patch[int(rng.integers(0, patch.shape[0])), int(rng.integers(0, patch.shape[1]))])
            else:
                patch[...] = int(round(float(patch.mean())))
    mosaic = {"block": block, "fill": fill, "strength": strength, "region": [left, top, right, bottom]}
    return Image.fromarray(pixels), mosaic
def write_sums(images: list[dict], freeze_dir: Path) -> None:
    rows = [item["sha256"] + "  " + item["file"] for item in images]
    rows.append(sha256_file(freeze_dir / "manifest.json") + "  manifest.json")
    (freeze_dir / "SHA256SUMS.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")


def verify_frozen(freeze_dir: Path) -> list[str]:
    sums = freeze_dir / "SHA256SUMS.txt"
    if not sums.is_file():
        return [f"missing {sums}"]
    problems: list[str] = []
    for line in sums.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, relative = line.partition("  ")
        path = freeze_dir / relative
        if not path.is_file():
            problems.append(f"missing {relative}")
        elif sha256_file(path) != digest:
            problems.append(f"changed {relative}")
    return problems


def build_inputs(freeze_dir: Path, font_dirs: tuple[Path, ...], force: bool = False) -> dict:
    manifest_path = freeze_dir / "manifest.json"
    if manifest_path.is_file() and not force:
        problems = verify_frozen(freeze_dir)
        if not problems:
            print(f"frozen inputs reused: {manifest_path}")
            return json.loads(manifest_path.read_text("utf-8"))
        raise SystemExit("frozen inputs are corrupt, rerun with --force: " + "; ".join(problems[:5]))

    freeze_dir.mkdir(parents=True, exist_ok=True)
    fonts = {role: resolve_font(role, font_dirs) for role in ROLE_FONTS}
    font_digests = {role: sha256_file(path) for role, path in fonts.items()}
    images: list[dict] = []
    for role, fill, strength, size in product(ROLE_FONTS, FILLS, STRENGTHS, SIZES):
        for index in range(LINES_PER_STRATUM):
            ident = f"{role}-{fill}-{strength}-{size}-{index:02d}"
            rng = np.random.default_rng(seed_of(ident))
            source = CORPUS[int(rng.integers(0, len(CORPUS)))]
            take = int(rng.integers(6, 11))
            start = int(rng.integers(0, len(source) - take + 1))
            text = source[start : start + take]
            canvas, geometry = render_line(rng, fonts[role], text, size)
            canvas, mosaic = apply_mosaic(rng, canvas, fill, strength, geometry)
            name = f"{ident}.png"
            path = freeze_dir / "images" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(path, format="PNG")
            offsets = [
                {"name": "gt", "dx": 0.0, "dy": 0.0},
                {"name": "off1", "dx": float(rng.choice([-1, 1])), "dy": float(rng.choice([-1, 1]))},
                {"name": "off2", "dx": float(rng.choice([-2, 2])), "dy": float(rng.choice([-2, 2]))},
            ]
            split = "holdout" if seed_of("split", ident) % SPLIT_MOD < SPLIT_HOLDOUT_TAKE else "tune"
            images.append({
                "id": ident,
                "file": f"images/{name}",
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "font_role": role,
                "font_name": fonts[role].name,
                "font_sha256": font_digests[role],
                "fill": fill,
                "strength": strength,
                "size": size,
                "block": mosaic["block"],
                "split": split,
                "text": text,
                "count": len(text),
                "geometry": geometry,
                "mosaic": mosaic,
                "offsets": offsets,
            })

    manifest = {
        "schema": "unmosaic-cjk-eval-inputs-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "generator": {
            "script": "training/evaluate.py",
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "note": "synthetic Pillow line render, one frame per image, no training data or training code",
        },
        "protocol": {
            "sizes": list(SIZES),
            "fills": list(FILLS),
            "strengths": {key: list(value) for key, value in STRENGTHS.items()},
            "k_values": list(K_VALUES),
            "lines_per_stratum": LINES_PER_STRATUM,
            "split_rule": f"seed_of('split', id) % {SPLIT_MOD} < {SPLIT_HOLDOUT_TAKE}",
            "tuning_split": ["tune"],
            "scored_split": "holdout",
            "crop_contract": "predict_line(x, baseline, size, advance, count)",
        },
        "fonts": {
            role: {"name": path.name, "path": str(path), "sha256": font_digests[role]}
            for role, path in fonts.items()
        },
        "totals": {
            "images": len(images),
            "glyphs": sum(item["count"] for item in images),
            "holdout_glyphs": sum(item["count"] for item in images if item["split"] == "holdout"),
        },
        "images": images,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    write_sums(images, freeze_dir)
    print(f"frozen {manifest['totals']} -> {freeze_dir}")
    return manifest
class Tally:
    """Per-slot and per-line hit counters for every K under one slice."""

    def __init__(self) -> None:
        self.slots = 0
        self.lines = 0
        self.slot_hits = {k: 0 for k in K_VALUES}
        self.line_hits = {k: 0 for k in K_VALUES}
        self.offsets = 0
        self.calls = 0
        self.seconds = 0.0

    def add(self, ranks: list[int], elapsed: float) -> None:
        self.lines += 1
        self.slots += len(ranks)
        self.calls += 1
        self.seconds += elapsed
        for k in K_VALUES:
            hits = sum(1 for rank in ranks if 1 <= rank <= k)
            self.slot_hits[k] += hits
            if hits == len(ranks) and ranks:
                self.line_hits[k] += 1

    def summary(self) -> dict:
        if not self.slots:
            return {"slots": 0, "lines": 0}
        out = {
            "slots": self.slots,
            "lines": self.lines,
            "calls": self.calls,
            "seconds": round(self.seconds, 6),
            "ms_per_line": round(1000.0 * self.seconds / max(1, self.calls), 3),
            "ms_per_slot": round(1000.0 * self.seconds / max(1, self.slots), 3),
        }
        for k in K_VALUES:
            out[f"top{k}"] = round(self.slot_hits[k] / self.slots, 4)
            out[f"line_at{k}"] = round(self.line_hits[k] / max(1, self.lines), 4)
        return out


def model_charset(model_path: Path) -> str:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    meta = dict(session.get_modelmeta().custom_metadata_map or {})
    charset = meta.get("charset") or ""
    if not charset:
        raise SystemExit(f"{model_path} carries no charset metadata, cannot count out-of-charset glyphs")
    return charset


def ink_of(path: Path) -> np.ndarray:
    gray = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    return 1.0 - gray / 255.0
LAYERS = (
    ("overall", lambda item, offset: "all"),
    ("offset", lambda item, offset: offset),
    ("font_role", lambda item, offset: item["font_role"]),
    ("size", lambda item, offset: str(item["size"])),
    ("fill", lambda item, offset: item["fill"]),
    ("strength", lambda item, offset: item["strength"]),
    ("font_strength", lambda item, offset: f"{item['font_role']}|{item['strength']}"),
    ("font_offset", lambda item, offset: f"{item['font_role']}|{offset}"),
)


def measure(freeze_dir: Path, model_path: Path, report_path: Path, records_path: Path, split: str) -> dict:
    problems = verify_frozen(freeze_dir)
    if problems:
        raise SystemExit("frozen inputs do not match SHA256SUMS.txt: " + "; ".join(problems[:5]))
    manifest = json.loads((freeze_dir / "manifest.json").read_text("utf-8"))
    if not model_path.is_file():
        raise SystemExit(f"model not found: {model_path}")

    from unmosaic.cjk_topk import predict_line

    charset = model_charset(model_path)
    known = set(charset)
    items = [item for item in manifest["images"] if split == "all" or item["split"] == split]
    if not items:
        raise SystemExit(f"no images in split {split!r}")

    tallies = {name: {} for name, _ in LAYERS}
    records: list[dict] = []
    oov_slots = 0
    total_slots = 0

    for order, item in enumerate(items, 1):
        ink = ink_of(freeze_dir / item["file"])
        geometry = item["geometry"]
        oov = [ch for ch in item["text"] if ch not in known]
        for offset in item["offsets"]:
            started = time.perf_counter()
            candidates = predict_line(
                model_path,
                ink,
                x=geometry["x"] + offset["dx"],
                baseline=geometry["baseline"] + offset["dy"],
                size=geometry["size"],
                advance=geometry["advance"],
                count=item["count"],
                k=SCORE_K,
            )
            elapsed = time.perf_counter() - started
            if len(candidates) != item["count"]:
                raise SystemExit(f"{item['id']}: got {len(candidates)} slots, expected {item['count']}")
            ranks = []
            for truth, candidate in zip(item["text"], candidates):
                hit = candidate.find(truth)
                ranks.append(hit + 1 if hit >= 0 else 0)
            for name, key_of in LAYERS:
                bucket = tallies[name].setdefault(key_of(item, offset["name"]), Tally())
                bucket.add(ranks, elapsed)
            oov_slots += len(oov)
            total_slots += item["count"]
            records.append({
                "id": item["id"],
                "offset": offset["name"],
                "dx": offset["dx"],
                "dy": offset["dy"],
                "font_role": item["font_role"],
                "size": item["size"],
                "fill": item["fill"],
                "strength": item["strength"],
                "block": item["block"],
                "split": item["split"],
                "text": item["text"],
                "ranks": ranks,
                "oov_slots": len(oov),
                "topk": {str(k): sum(1 for r in ranks if 1 <= r <= k) for k in K_VALUES},
                "seconds": round(elapsed, 6),
            })
        if order % 20 == 0 or order == len(items):
            print(f"scored {order}/{len(items)} lines")

    report = {
        "schema": "unmosaic-cjk-eval-report-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": split,
        "model": {"path": str(model_path), "sha256": sha256_file(model_path), "charset_len": len(charset)},
        "inputs": {
            "manifest": str(freeze_dir / "manifest.json"),
            "manifest_sha256": sha256_file(freeze_dir / "manifest.json"),
            "seed": manifest["seed"],
            "lines": len(items),
            "glyphs": total_slots,
        },
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "pillow": Image.__version__},
        "out_of_charset": {
            "slots": oov_slots,
            "rate": round(oov_slots / max(1, total_slots), 4),
        },
        "layers": {name: {key: bucket.summary() for key, bucket in buckets.items()} for name, buckets in tallies.items()},
    }
    try:
        import onnxruntime as ort

        report["runtime"]["onnxruntime"] = ort.__version__
    except Exception:
        pass

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with open(records_path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    overall = report["layers"]["overall"]["all"]
    print(json.dumps(overall, ensure_ascii=False))
    print(f"report -> {report_path}")
    return report

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frozen holdout evaluation for the coarse CJK Top-K classifier")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true", help="build frozen inputs and checksums, then stop")
    mode.add_argument("--measure", action="store_true", help="score the frozen inputs with the ONNX model")
    parser.add_argument("--force", action="store_true", help="rebuild frozen inputs even if they already verify")
    parser.add_argument(
        "--eval-root",
        default=os.environ.get("UNMOSAIC_EVAL_ROOT", str(LAB_ROOT / "eval")),
        help="directory holding freeze/, report.json and records.jsonl",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("UNMOSAIC_MODEL", str(LAB_ROOT / "run" / "cjk.onnx")),
        help="coarse CJK ONNX model to score",
    )
    parser.add_argument(
        "--font-dir",
        action="append",
        default=None,
        help="font search directory, repeatable, defaults to <repo>/fonts and the Windows font directory",
    )
    parser.add_argument("--split", default="holdout", choices=("holdout", "tune", "all"), help="split to report")
    parser.add_argument("--report", default=None, help="report path, defaults to <eval-root>/report.json")
    parser.add_argument("--records", default=None, help="records path, defaults to <eval-root>/records.jsonl")
    args = parser.parse_args(argv)

    eval_root = Path(args.eval_root)
    freeze_dir = eval_root / "freeze"
    font_dirs = tuple(Path(entry) for entry in (args.font_dir or FONT_DIRS))

    if args.freeze:
        build_inputs(freeze_dir, font_dirs, force=args.force)
        return 0
    if args.measure:
        measure(
            freeze_dir,
            Path(args.model),
            Path(args.report) if args.report else eval_root / "report.json",
            Path(args.records) if args.records else eval_root / "records.jsonl",
            args.split,
        )
        return 0
    parser.error("choose --freeze or --measure")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())