"""Contract tests for the ONNX single-glyph CJK coarse screener."""

from __future__ import annotations

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from unmosaic import cjk_topk
from unmosaic.cjk_topk import CjkModelError, predict_line

CHARSET = "".join(chr(0x4E00 + index) for index in range(32))


def _write_model(path, weights, charset=CHARSET, schema="unmosaic-cjk-v1", side=32):
    weights = np.asarray(weights, dtype=np.float32)
    images = onnx.helper.make_tensor_value_info("images", onnx.TensorProto.FLOAT, ["N", 1, side, side])
    logits = onnx.helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, ["N", weights.shape[1]])
    tensor = onnx.helper.make_tensor(
        "weights", onnx.TensorProto.FLOAT, list(weights.shape), weights.ravel().tolist()
    )
    nodes = [
        onnx.helper.make_node("Flatten", ["images"], ["flat"], axis=1),
        onnx.helper.make_node("MatMul", ["flat", "weights"], ["logits"]),
    ]
    graph = onnx.helper.make_graph(nodes, "coarse", [images], [logits], [tensor])
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 9
    del model.metadata_props[:]
    for key, value in (("schema", schema), ("charset", charset)):
        prop = model.metadata_props.add()
        prop.key, prop.value = key, value
    onnx.save(model, str(path))
    return path


def _mean_weights(scale=1.0):
    return np.repeat((np.arange(len(CHARSET), dtype=np.float32) + 1.0)[None, :], 32 * 32, axis=0) * scale


def _column_weights():
    weights = np.zeros((32 * 32, len(CHARSET)), dtype=np.float32)
    for pixel in range(32 * 32):
        weights[pixel, pixel % 32] = 1.0
    return weights


def test_predict_line_orders_candidates_and_blanks(tmp_path):
    path = _write_model(tmp_path / "mean.onnx", _mean_weights(1.0 / (32 * 32)))
    ink = np.zeros((32, 64), dtype=np.float32)
    ink[6:18, 2:16] = 1.0
    ink[6:18, 34:48] = 1.0

    candidates = predict_line(path, ink, x=0.0, baseline=20.0, size=16.0, advance=16.0, count=4, k=5)

    expected = "".join(reversed(CHARSET))[:5]
    assert len(candidates) == 4
    assert candidates[0] == expected and candidates[2] == expected
    assert candidates[1] == "" and candidates[3] == ""


def test_predict_line_aligns_tiles_to_advance(tmp_path):
    path = _write_model(tmp_path / "columns.onnx", _column_weights())
    ink = np.zeros((32, 32), dtype=np.float32)
    ink[:, 12:16] = 1.0

    aligned = predict_line(path, ink, x=8.0, baseline=0.86 * 32, size=32.0, advance=8.0, count=1, k=3)
    assert aligned[0][0] == CHARSET[4]
    assert aligned[0] == CHARSET[4:7]

    shifted = predict_line(path, ink, x=0.0, baseline=0.86 * 32, size=32.0, advance=8.0, count=1, k=1)
    assert shifted[0] == CHARSET[12]


def test_predict_line_pads_out_of_bounds_and_reuses_session(tmp_path):
    path = _write_model(tmp_path / "pad.onnx", _column_weights())
    ink = np.zeros((32, 32), dtype=np.float32)
    cjk_topk._CACHE.clear()

    candidates = predict_line(path, ink[:, :4], x=-8.0, baseline=0.86 * 32, size=32.0, advance=8.0, count=2, k=4)
    assert candidates == ["", ""]
    assert len(cjk_topk._CACHE) == 1
    predict_line(path, ink[:, :4], x=-8.0, baseline=0.86 * 32, size=32.0, advance=8.0, count=2, k=4)
    assert len(cjk_topk._CACHE) == 1


def test_predict_line_rejects_missing_or_incompatible_models(tmp_path):
    with pytest.raises(CjkModelError):
        predict_line(tmp_path / "absent.onnx", np.zeros((8, 8), np.float32), x=0.0, baseline=8.0, size=8.0,
                     advance=8.0, count=1)

    bad_schema = _write_model(tmp_path / "schema.onnx", _column_weights(), schema="other-v0")
    with pytest.raises(CjkModelError, match="schema"):
        predict_line(bad_schema, np.zeros((32, 32), np.float32), x=0.0, baseline=27.5, size=32.0, advance=32.0, count=1)

    bad_charset = _write_model(tmp_path / "short.onnx", _column_weights(), charset=CHARSET[:8])
    with pytest.raises(CjkModelError, match="charset"):
        predict_line(bad_charset, np.zeros((32, 32), np.float32), x=0.0, baseline=27.5, size=32.0, advance=32.0, count=1)

    bad_side = _write_model(tmp_path / "side.onnx", np.zeros((16 * 16, len(CHARSET)), np.float32), side=16)
    with pytest.raises(CjkModelError, match="input shape"):
        predict_line(bad_side, np.zeros((32, 32), np.float32), x=0.0, baseline=27.5, size=32.0, advance=32.0, count=1)
