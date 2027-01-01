"""Coarse single-glyph CJK screening with an ONNX Top-K classifier.

The model is trained by ``training/train.py`` and consumes one 32 x 32 ink tile
per glyph slot, ``images`` float32 ``[N, 1, 32, 32]`` (0 paper, 1 ink), and
returns ``logits`` float32 ``[N, C]`` indexed by the ordered charset metadata.
Callers use the decoded candidates as a coarse per-slot prior.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

TILE = 32
SCHEMA = "unmosaic-cjk-v1"
BASELINE_SHIFT = 0.86
MAX_THREADS = 4

_CACHE: dict[tuple[str, int, int], tuple[object, str]] = {}
_CACHE_LOCK = threading.Lock()


class CjkModelError(RuntimeError):
    """Raised when the coarse CJK model, its runtime, or its contract is unusable."""


def _validate(session: object, path: Path) -> str:
    meta = dict(session.get_modelmeta().custom_metadata_map or {})
    if meta.get("schema") != SCHEMA:
        raise CjkModelError(f"{path} declares schema {meta.get('schema')!r}, expected {SCHEMA!r}")
    charset = meta.get("charset") or ""
    if not charset:
        raise CjkModelError(f"{path} has no charset metadata")
    if len(set(charset)) != len(charset):
        raise CjkModelError(f"{path} charset repeats characters")
    if any(ch.isspace() for ch in charset):
        raise CjkModelError(f"{path} charset contains whitespace")

    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or inputs[0].name != "images":
        raise CjkModelError(f"{path} inputs are {[i.name for i in inputs]}, expected ['images']")
    if inputs[0].type != "tensor(float)":
        raise CjkModelError(f"{path} input type is {inputs[0].type}, expected tensor(float)")
    if [v for v in inputs[0].shape[1:]] != [1, TILE, TILE]:
        raise CjkModelError(f"{path} input shape is {inputs[0].shape}, expected [N, 1, {TILE}, {TILE}]")
    if isinstance(inputs[0].shape[0], int):
        raise CjkModelError(f"{path} input batch is fixed at {inputs[0].shape[0]}, expected a dynamic first dimension")
    if len(outputs) != 1 or outputs[0].name != "logits":
        raise CjkModelError(f"{path} outputs are {[o.name for o in outputs]}, expected ['logits']")
    if outputs[0].type != "tensor(float)" or len(outputs[0].shape) != 2:
        raise CjkModelError(f"{path} output is {outputs[0].type} {outputs[0].shape}, expected [N, C] float32")
    if isinstance(outputs[0].shape[0], int):
        raise CjkModelError(f"{path} output batch is fixed at {outputs[0].shape[0]}, expected a dynamic first dimension")
    classes = outputs[0].shape[1]
    if isinstance(classes, int) and classes != len(charset):
        raise CjkModelError(f"{path} logits width {classes} does not match charset length {len(charset)}")
    return charset


def _load(model_path: Path | str) -> tuple[object, str]:
    path = Path(model_path)
    try:
        stat = path.stat()
    except OSError as exc:
        raise CjkModelError(f"coarse CJK model not found: {path}") from exc
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
    if cached is not None:
        return cached
    try:
        import onnxruntime as ort
    except Exception as exc:
        raise CjkModelError(f"onnxruntime is not installed, install unmosaic[onnx]: {exc}") from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, min(MAX_THREADS, os.cpu_count() or 1))
    options.inter_op_num_threads = 1
    try:
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise CjkModelError(f"cannot load ONNX model {path}: {exc}") from exc
    entry = (session, _validate(session, path))
    with _CACHE_LOCK:
        if len(_CACHE) >= 8:
            _CACHE.clear()
        _CACHE[key] = entry
    return entry


def _crop(ink: np.ndarray, *, x: float, baseline: float, size: float, advance: float, count: int) -> np.ndarray:
    side = int(round(size))
    if side <= 0:
        raise CjkModelError(f"glyph box size must be positive, got {size!r}")
    height, width = ink.shape
    top = int(round(baseline - BASELINE_SHIFT * size))
    tiles = np.zeros((count, side, side), dtype=np.float32)
    for index in range(count):
        left = int(round(x + index * advance))
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(width, left + side), min(height, top + side)
        if x1 <= x0 or y1 <= y0:
            continue
        tiles[index, y0 - top : y1 - top, x0 - left : x1 - left] = ink[y0:y1, x0:x1]
    return tiles


def _batch(tiles: np.ndarray) -> np.ndarray:
    from PIL import Image

    batch = np.empty((tiles.shape[0], 1, TILE, TILE), dtype=np.float32)
    for index, tile in enumerate(tiles):
        image = Image.fromarray(np.clip(tile, 0.0, 1.0).astype(np.float32))
        batch[index, 0] = np.asarray(image.resize((TILE, TILE), Image.BILINEAR), dtype=np.float32)
    return batch


def predict_line(
    model_path: Path | str,
    ink: np.ndarray,
    *,
    x: float,
    baseline: float,
    size: float,
    advance: float,
    count: int,
    k: int = 128,
    _evidence: dict[str, object] | None = None,
) -> list[str]:
    """Return per-slot candidate strings in descending logit order.

    ``ink`` is a 2-D float32 array of ink amount (0 paper, 1 ink). Slot ``i``
    covers ``size`` square at ``round(x + i * advance), round(baseline - 0.86 * size)``,
    zero padded past the array edges and bilinearly resized to 32 x 32. All slots
    are scored in one CPU inference pass. A slot without ink yields ``""``.

    ``_evidence`` is an internal out-parameter. When given it receives the model
    ``charset``, ``logits`` and ``slots`` from this same call, so callers can
    audit the line without loading the model again. It is written only after a
    successful load and inference, leaving the caller free to fall back on any
    ``CjkModelError``.
    """
    session, charset = _load(model_path)
    array = np.asarray(ink, dtype=np.float32)
    if array.ndim != 2:
        raise CjkModelError(f"ink must be 2-D, got shape {array.shape}")
    slots = int(count)
    if slots < 0:
        raise CjkModelError(f"count must be non-negative, got {count!r}")
    if slots == 0:
        return []

    tiles = _crop(array, x=x, baseline=baseline, size=size, advance=advance, count=slots)
    try:
        outputs = session.run(None, {"images": _batch(tiles)})
    except Exception as exc:
        raise CjkModelError(f"ONNX inference failed: {exc}") from exc
    logits = np.asarray(outputs[0], dtype=np.float32)
    if not np.isfinite(logits).all():
        raise CjkModelError("ONNX logits contain non-finite values")
    if logits.shape != (slots, len(charset)):
        raise CjkModelError(f"logits shape {logits.shape}, expected {(slots, len(charset))}")

    take = max(1, min(int(k), len(charset)))
    ordered = list(charset)
    candidates: list[str] = []
    for row, tile in zip(logits, tiles):
        if float(tile.max()) <= 0.0:
            candidates.append("")
            continue
        top = np.argsort(-row, kind="stable")[:take]
        candidates.append("".join(ordered[int(index)] for index in top))
    if _evidence is not None:
        _evidence["charset"], _evidence["slots"] = charset, list(candidates)
        _evidence["logits"] = logits
    return candidates


def _line_layout(luma: np.ndarray, *, size: float | None, count: int | None, spec: object | None = None):
    """Estimate (ink, x, baseline, side, slots) from the centred ink bounding box.

    ``ink`` keeps the declared contrast scale (0 paper, 1 full ink) instead of
    being stretched by the reach, so faint mean-degraded lines keep their true
    ink amount. The bounding box then supplies a centred em origin, and the
    baseline is inferred from the box centre rather than its bottom row.
    """
    arr = np.asarray(luma, dtype=np.float32)
    if arr.ndim != 2 or not arr.size:
        return None, "not_2d"
    if spec is not None and hasattr(spec, "fg") and hasattr(spec, "bg"):
        bg, span = float(spec.bg), abs(float(spec.fg) - float(spec.bg))
    else:
        bg = 255.0 if float(np.median(arr)) >= 127.0 else 0.0
        span = 255.0
    if span < 16.0 or float(np.abs(arr - bg).max()) < 8.0:
        return None, "blank"
    alpha = np.clip(np.abs(arr - bg) / span, 0.0, 1.0)
    peak = float(np.percentile(alpha, 99.5))
    if peak < 0.08:
        return None, "blank"
    mask = alpha >= max(0.12, 0.35 * peak)
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None, "blank"
    height, width = int(rows[-1] - rows[0] + 1), int(cols[-1] - cols[0] + 1)
    if int(mask.sum()) < 16 or height < 6 or width < 6:
        return None, "sparse"
    side = float(int(size)) if size else max(6.0, round(height / BASELINE_SHIFT))
    slots = int(count) if count else max(1, int(round(width / side)))
    slots = max(1, min(slots, 512))
    x = (float(cols[0]) + float(cols[-1]) + 1.0) / 2.0 - slots * side / 2.0
    center_y = (float(rows[0]) + float(rows[-1]) + 1.0) / 2.0
    baseline = center_y + (BASELINE_SHIFT - 0.5) * side
    return (alpha, x, baseline, side, slots), ""


def _short(exc: Exception) -> str:
    text = " ".join(str(exc).split())
    return (type(exc).__name__ + ": " + text)[:160] if text else type(exc).__name__


def screen_charset(
    model_path: Path | str,
    luma: np.ndarray,
    *,
    charset: str,
    budget: int,
    k: int = 128,
    size: float | None = None,
    count: int | None = None,
    spec: object | None = None,
    evidence: dict[str, object] | None = None,
) -> tuple[str | None, dict[str, object]]:
    """Propose an S1 candidate budget from coarse model votes over the whole line.

    ``charset`` is ordered by frequency, so its head is the baseline coarse
    screen. The model may only replace a share of that baseline. Per em, the
    number of independent sampled blocks is ``size / max(block_x, block_y)``.
    At four blocks or fewer a glyph is barely sampled and the coarse model
    adds no evidence, so the whole line is skipped without loading the model.
    Between four and eight blocks the replaceable share ramps linearly from
    zero to half. Above that it stays at half, keeping the frequency head for
    recall. Filled positions come from per-slot Top-K candidates merged round
    robin across slots, then the remaining budget is topped up in charset
    order. Output keeps the original charset order.

    ``info`` is JSON friendly and always carries ``status`` and ``reason``.
    ``status`` is ``ok`` when the model replaced at least one slot,
    ``skipped`` for ``no_budget``/``not_2d``/``blank``/``sparse``/``sparse_grid``
    or when every suggestion was already in the budget, and ``error`` when the
    model is missing, unreadable, incompatible or its output is unusable.
    ``recommended`` counts positions the model added from outside the original
    ``charset[:budget]`` baseline, so a suggestion the baseline already held
    never marks the line as screened.
    Returns ``(None, info)`` on skip and error so callers keep the baseline.

    ``evidence``, when given, is filled with ``charset`` and ``slots`` from the
    same inference call. ``slots[i]`` is the per-position Top-K string and
    ``charset`` is the model alphabet, letting callers audit a line without a
    second run. ``predict_line`` keeps its public return value.
    """
    info: dict[str, object] = {"status": "skipped", "reason": "", "budget": int(budget), "k": int(k)}
    if budget <= 0 or not charset:
        info["reason"] = "no_budget"
        return None, info
    layout, reason = _line_layout(luma, size=size, count=count, spec=spec)
    if layout is None:
        info["reason"] = reason
        return None, info
    ink, x, baseline, side, slots = layout
    info.update(size=side, count=slots)
    share = 0.5
    blocks = None
    block = max(float(getattr(spec, "block_x", 0.0) or 0.0), float(getattr(spec, "block_y", 0.0) or 0.0))
    if spec is not None and block > 0.0:
        blocks = side / block
        info["blocks"] = round(blocks, 3)
        share = 0.0 if blocks <= 4.0 else min(0.5, 0.5 * (blocks - 4.0) / 4.0)
    model_budget = int(round(int(budget) * share))
    head = int(budget) - model_budget
    info.update(share=round(share, 3), model_budget=model_budget)
    if blocks is not None and blocks <= 4.0:
        info.update(status="skipped", reason="sparse_grid")
        return None, info
    if model_budget <= 0:
        info.update(status="skipped", reason="no_model_budget")
        return None, info
    try:
        candidates = predict_line(model_path, ink, x=x, baseline=baseline, size=side, advance=side,
                                  count=slots, k=k, _evidence=evidence)
    except CjkModelError as exc:
        info.update(status="error", reason=_short(exc))
        return None, info

    allowed = set(charset)
    merged: list[str] = []
    for rank in range(max((len(text) for text in candidates), default=0)):
        for text in candidates:
            if rank < len(text) and text[rank] in allowed:
                merged.append(text[rank])
        if len(merged) >= 2 * budget:
            break
    ranked = list(dict.fromkeys(merged))
    picked = list(charset[: min(head, len(charset))])
    seen, baseline = set(picked), set(charset[: min(budget, len(charset))])
    recommended = 0
    for ch in ranked:
        if len(picked) >= budget:
            break
        if ch in seen:
            continue
        seen.add(ch)
        picked.append(ch)
        recommended += ch not in baseline
    for ch in charset:
        if len(picked) >= budget:
            break
        if ch in seen:
            continue
        seen.add(ch)
        picked.append(ch)
    info.update(recommended=recommended, slots=len(candidates))
    if not ranked:
        info["reason"] = "no_candidates"
        return None, info
    if not recommended:
        info["reason"] = "no_replacement"
        return None, info
    info["status"] = "ok"
    return "".join(ch for ch in charset if ch in seen), info
