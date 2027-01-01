"""Train and export the single-glyph CJK Top-K coarse classifier.

Data contract with ``training/data.py``::

    from training.data import GlyphSampler
    sampler = GlyphSampler(charset, device, seed=seed)
    images, labels = sampler.batch(batch_size)

``images`` is float32 ``[N, 1, 32, 32]`` holding ink amount (0 paper, 1 full ink)
and ``labels`` is ``torch.long`` ``[N]`` indexing ``charset``. Both live on
``device``. The tile crop is ``x = pen start``, ``y = baseline - 0.86 * size``,
side ``size``, bilinear resampled to 32 x 32.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CHARSET_POOL = 4000
CHARSET_SIZE = 3500
IMAGE_SIZE = 32
IN_CHANNELS = 1
SCHEMA = "unmosaic-cjk-v1"
ONNX_OPSET = 17
REPO_ROOT = Path(__file__).resolve().parent.parent


def build_charset(size: int = CHARSET_SIZE) -> str:
    """Return the ordered CJK charset shared by training, export and evaluation."""
    from unmosaic.lattice import _load_top_cjk_chars

    ordered = "".join(
        dict.fromkeys(c for c in _load_top_cjk_chars(CHARSET_POOL) if "\u4e00" <= c <= "\u9fff")
    )
    if len(ordered) < size:
        raise RuntimeError(f"only {len(ordered)} CJK chars available, need {size}")
    return ordered[:size]


def charset_digest(charset: str) -> str:
    return hashlib.sha256(charset.encode("utf-8")).hexdigest()


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions plus identity shortcut, stride preserved."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        y = self.bn2(self.conv2(y))
        return F.relu(y + x, inplace=True)


class GlyphCNN(nn.Module):
    """Light residual CNN that keeps a 4x4 spatial map before classifying."""

    def __init__(
        self,
        num_classes: int,
        widths: tuple[int, ...] = (24, 48, 80, 128),
        blocks: tuple[int, ...] = (1, 1, 2, 1),
        feature_dim: int = 192,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        stages: list[nn.Module] = []
        in_channels = IN_CHANNELS
        for index, (width, count) in enumerate(zip(widths, blocks)):
            stages.append(nn.Conv2d(in_channels, width, 3, stride=1 if index == 0 else 2, padding=1, bias=False))
            stages.append(nn.BatchNorm2d(width))
            stages.append(nn.ReLU(inplace=True))
            stages.extend(ResidualBlock(width) for _ in range(count))
            in_channels = width
        self.features = nn.Sequential(*stages)
        side = IMAGE_SIZE // (2 ** (len(widths) - 1))
        self.head = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(in_channels * side * side, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(images))


def _stamp_metadata(path: Path, charset: str) -> None:
    import onnx

    proto = onnx.load(str(path))
    del proto.metadata_props[:]
    for key, value in (("charset", charset), ("schema", SCHEMA)):
        prop = proto.metadata_props.add()
        prop.key, prop.value = key, value
    onnx.save_model(proto, str(path), save_as_external_data=False)


def _external_initializers(proto) -> list[str]:
    import onnx

    names = []
    for tensor in proto.graph.initializer:
        if tensor.data_location != onnx.TensorProto.DEFAULT:
            names.append(tensor.name)
    return names


def verify_onnx(path: Path, charset: str, reference: nn.Module | None = None) -> dict:
    """Run onnx.checker plus onnxruntime, optionally against the torch reference."""
    import numpy as np
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(str(path))
    proto = onnx.load(str(path))
    meta = {prop.key: prop.value for prop in proto.metadata_props}
    if meta.get("charset") != charset:
        raise RuntimeError("ONNX charset metadata does not match the training charset")
    if meta.get("schema") != SCHEMA:
        raise RuntimeError(f"ONNX schema metadata is {meta.get('schema')!r}, expected {SCHEMA!r}")
    external = _external_initializers(proto)
    if external:
        raise RuntimeError(f"ONNX export is not self-contained, {len(external)} external tensors")

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if [item.name for item in inputs] != ["images"] or [item.name for item in outputs] != ["logits"]:
        raise RuntimeError(f"unexpected ONNX io names {[i.name for i in inputs]} -> {[o.name for o in outputs]}")
    if inputs[0].type != "tensor(float)" or inputs[0].shape[1:] != [IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE]:
        raise RuntimeError(f"unexpected ONNX input spec {inputs[0].type} {inputs[0].shape}")

    rng = np.random.default_rng(20270101)
    parity: dict[int, float] = {}
    for batch in (1, 5):
        data = rng.uniform(0.0, 1.0, (batch, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)
        (logits,) = session.run(None, {"images": data})
        if logits.dtype != np.float32:
            raise RuntimeError(f"ONNX logits dtype is {logits.dtype}, expected float32")
        if logits.shape != (batch, len(charset)):
            raise RuntimeError(f"ONNX logits shape is {logits.shape}, expected {(batch, len(charset))}")
        if reference is not None:
            with torch.no_grad():
                expected = reference(torch.from_numpy(data)).numpy()
            delta = float(np.abs(expected - logits).max())
            parity[batch] = delta
            if delta > 2e-2:
                raise RuntimeError(f"ONNX/torch parity drifted by {delta:.4g} at batch {batch}")

    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "input": f"{inputs[0].type} {inputs[0].shape}",
        "output": f"{outputs[0].type} {outputs[0].shape}",
        "opset": [(op.domain, op.version) for op in proto.opset_import],
        "ir_version": proto.ir_version,
        "charset_len": len(charset),
        "max_abs_diff": parity,
        "ort": ort.__version__,
    }


def export_onnx(model: nn.Module, charset: str, path: Path) -> dict:
    """Export, stamp and validate an ONNX file, then publish it with an atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    reference = copy.deepcopy(model).to("cpu").float().eval()
    dummy = torch.zeros(2, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    staged = path.with_name(path.name + ".staged")
    with torch.no_grad():
        torch.onnx.export(
            reference,
            dummy,
            str(staged),
            input_names=["images"],
            output_names=["logits"],
            dynamic_axes={"images": {0: "N"}, "logits": {0: "N"}},
            opset_version=ONNX_OPSET,
            do_constant_folding=True,
            export_params=True,
            keep_initializers_as_inputs=False,
            dynamo=False,
        )
    _stamp_metadata(staged, charset)
    info = verify_onnx(staged, charset, reference=reference)
    info["bytes"] = staged.stat().st_size
    info["params"] = sum(parameter.numel() for parameter in reference.parameters())
    os.replace(staged, path)
    info["path"] = str(path)
    return info


def check_batch(images, labels, batch_size: int, classes: int) -> None:
    """One-shot guard on the cross-module sampler contract."""
    if not torch.is_tensor(images) or not torch.is_tensor(labels):
        raise TypeError(f"sampler.batch must return tensors, got {type(images)} and {type(labels)}")
    if tuple(images.shape) != (batch_size, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"images shape {tuple(images.shape)} != {(batch_size, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)}")
    if images.dtype != torch.float32:
        raise ValueError(f"images dtype {images.dtype} != torch.float32")
    if tuple(labels.shape) != (batch_size,):
        raise ValueError(f"labels shape {tuple(labels.shape)} != {(batch_size,)}")
    if labels.dtype != torch.long:
        raise ValueError(f"labels dtype {labels.dtype} != torch.long")
    low, high = float(images.min()), float(images.max())
    if low < -0.01 or high > 1.01:
        raise ValueError(f"images must be raw ink in [0,1], observed [{low:.3f}, {high:.3f}]")
    if int(labels.min()) < 0 or int(labels.max()) >= classes:
        raise ValueError(f"labels outside [0,{classes}), observed [{int(labels.min())},{int(labels.max())}]")


def learning_rate(step: int, args: argparse.Namespace) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / max(1, args.warmup)
    span = max(1, args.steps - args.warmup)
    progress = min(1.0, (step - args.warmup) / span)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine)


def resume_seed(base_seed: int, start_step: int) -> int:
    """Give a resumed run its own sampling stream instead of replaying the first one."""
    if start_step <= 0:
        return base_seed
    return (base_seed * 1_000_003 + start_step) % (2**31 - 1)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the CJK glyph coarse classifier")
    parser.add_argument("--run-dir", type=Path, default=REPO_ROOT.parent / "unmosaic-lab" / "v6" / "run")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.02)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16")
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--native-sizes", default="", help="comma separated source glyph sizes, empty keeps the legacy order")
    parser.add_argument("--legacy-share", type=float, default=0.25, help="share of batches kept on the legacy resample-then-mosaic order")
    parser.add_argument("--init-from", type=Path, default=None, help="initialise weights from a checkpoint before training")
    parser.add_argument("--charset-size", type=int, default=CHARSET_SIZE)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--ckpt-every", type=int, default=200)
    parser.add_argument("--export-every", type=int, default=1000)
    parser.add_argument("--max-minutes", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--export-only", action="store_true", help="re-export an existing checkpoint")
    return parser.parse_args(argv)


def _plain_args(args: argparse.Namespace) -> dict:
    """Record run options as plain types so a checkpoint reloads under ``weights_only=True``."""
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def load_checkpoint(path: Path, device):
    """Load a checkpoint without unpickling arbitrary objects.

    New checkpoints hold tensors, numbers, strings and dictionaries only, so they
    load under the safe weights-only unpickler. Older ones stored ``Path``
    objects in their recorded arguments, and that unpickler rejects them unless
    the path classes are allowlisted. Only the two standard path classes are
    added, nothing else.
    """
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except pickle.UnpicklingError as error:
        message = str(error)
        if "pathlib.WindowsPath" not in message and "pathlib.PosixPath" not in message:
            raise
        import pathlib

        with torch.serialization.safe_globals([pathlib.PosixPath, pathlib.WindowsPath]):
            return torch.load(path, map_location=device, weights_only=True)


def save_checkpoint(path: Path, model: nn.Module, optimizer, step: int, charset: str, args, loss: float) -> None:
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "charset": charset,
        "charset_digest": charset_digest(charset),
        "loss": loss,
        "args": _plain_args(args),
    }
    staged = path.with_name(path.name + ".tmp")
    torch.save(payload, staged)
    os.replace(staged, path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    native_sizes = tuple(int(part) for part in args.native_sizes.replace(",", " ").split() if part)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    args.run_dir = Path(args.run_dir)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.run_dir / "train.log"

    def log(message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    charset = build_charset(args.charset_size)
    classes = len(charset)
    model = GlyphCNN(classes, dropout=args.dropout).to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    log(
        f"init device={device} classes={classes} params={parameters / 1e6:.2f}M "
        f"charset_sha256={charset_digest(charset)[:16]} amp={args.amp} batch={args.batch_size} steps={args.steps}"
    )
    (args.run_dir / "charset.txt").write_text(charset, encoding="utf-8")

    if args.init_from is not None:
        payload = load_checkpoint(args.init_from, device)
        if payload.get("charset") != charset:
            raise RuntimeError("init-from checkpoint charset differs from the current charset")
        model.load_state_dict(payload["model"])
        log(f"init-from path={args.init_from} step={payload.get('step')} loss={payload.get('loss')}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.99))
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.amp)
    use_amp = amp_dtype is not None and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and args.amp == "fp16")

    checkpoint_path = args.run_dir / "ckpt_last.pt"
    start_step = 0
    resumed = False
    if checkpoint_path.is_file() and not args.no_resume:
        payload = load_checkpoint(checkpoint_path, device)
        if payload.get("charset") != charset:
            raise RuntimeError("checkpoint charset differs from the current charset, use --no-resume or another run dir")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start_step = int(payload["step"])
        resumed = True
        log(f"resume step={start_step} loss={payload.get('loss', float('nan')):.4f}")

    if args.export_only:
        if not resumed:
            raise SystemExit(f"--export-only needs a checkpoint at {checkpoint_path}")
        info = export_onnx(model, charset, args.run_dir / "cjk.onnx")
        log(f"export-only {json.dumps(info)}")
        return 0

    from training.data import GlyphSampler

    sampler_seed = resume_seed(args.seed, start_step)
    log(f"sampler seed={sampler_seed}")
    sampler = GlyphSampler(
        charset,
        device,
        seed=sampler_seed,
        native_sizes=native_sizes,
        legacy_share=args.legacy_share,
    )
    distribution = sampler.describe()
    log(f"distribution {json.dumps(distribution)}")

    started = time.perf_counter()
    running_loss = 0.0
    running_hits = 0.0
    running_count = 0
    last_loss = float("nan")
    seen_images = 0
    completed_step = start_step
    stop_reason = "completed"
    try:
        for step in range(start_step, args.steps):
            current_lr = learning_rate(step, args)
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            images, labels = sampler.batch(args.batch_size)
            if step == start_step:
                check_batch(images, labels, args.batch_size, classes)
            if images.device != device:
                images = images.to(device, non_blocking=True)
            if labels.device != device:
                labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(images)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.02)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            with torch.no_grad():
                hits = (logits.detach().argmax(1) == labels).float().sum()
            running_loss += float(loss.detach())
            running_hits += float(hits)
            running_count += 1
            seen_images += args.batch_size
            last_loss = float(loss.detach())

            completed = step + 1
            completed_step = completed
            if completed % args.log_every == 0:
                elapsed = time.perf_counter() - started
                steps_done = completed - start_step
                rate = steps_done / max(1e-9, elapsed)
                eta = (args.steps - completed) / max(1e-9, rate)
                log(
                    f"step={completed} loss={running_loss / max(1, running_count):.4f} "
                    f"acc={running_hits / max(1, running_count * args.batch_size):.4f} lr={current_lr:.2e} "
                    f"img/s={args.batch_size * rate:.0f} eta={eta / 60:.1f}m"
                )
                with (args.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({
                        "step": completed,
                        "loss": running_loss / max(1, running_count),
                        "acc": running_hits / max(1, running_count * args.batch_size),
                        "lr": current_lr,
                        "images_per_s": args.batch_size * rate,
                    }) + "\n")
                running_loss, running_hits, running_count = 0.0, 0.0, 0

            if completed % args.ckpt_every == 0 or completed == args.steps:
                save_checkpoint(checkpoint_path, model, optimizer, completed, charset, args, last_loss)
            if args.export_every > 0 and completed % args.export_every == 0 and completed < args.steps:
                info = export_onnx(model, charset, args.run_dir / f"stage_{completed:07d}.onnx")
                log(f"stage-export step={completed} bytes={info['bytes']} parity={info['max_abs_diff']}")
            if args.max_minutes > 0 and (time.perf_counter() - started) / 60.0 >= args.max_minutes:
                stop_reason = f"time-budget {args.max_minutes}m"
                log(f"stopping at step={completed} after {stop_reason}")
                save_checkpoint(checkpoint_path, model, optimizer, completed, charset, args, last_loss)
                break
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        log(f"interrupted, saving checkpoint (last_loss={last_loss:.4f})")
        save_checkpoint(checkpoint_path, model, optimizer, completed_step, charset, args, last_loss)
    elapsed = time.perf_counter() - started
    info = export_onnx(model, charset, args.run_dir / "cjk.onnx")
    summary = {
        "stop_reason": stop_reason,
        "steps": args.steps,
        "seen_images": seen_images,
        "seed": args.seed,
        "sampler_seed": sampler_seed,
        "native_sizes": list(native_sizes),
        "legacy_share": args.legacy_share,
        "init_from": str(args.init_from) if args.init_from is not None else None,
        "distribution": distribution,
        "minutes": round(elapsed / 60.0, 2),
        "images_per_s": round(seen_images / max(1e-9, elapsed), 1),
        "last_loss": last_loss,
        "params": info["params"],
        "onnx": info,
    }
    (args.run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"done {json.dumps({k: v for k, v in summary.items() if k != 'onnx'})}")
    log(f"onnx {json.dumps(info)}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
