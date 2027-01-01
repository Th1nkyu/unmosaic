"""Contract tests for the v6 glyph training package and its ONNX export."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
np = pytest.importorskip("numpy")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training import train as training  # noqa: E402


def test_charset_is_ordered_unique_cjk():
    charset = training.build_charset(3500)
    assert len(charset) == 3500
    assert len(set(charset)) == 3500
    assert all("\u4e00" <= char <= "\u9fff" for char in charset)

    from unmosaic.lattice import _load_top_cjk_chars

    pool = "".join(dict.fromkeys(c for c in _load_top_cjk_chars(4000) if "\u4e00" <= c <= "\u9fff"))
    assert charset == pool[:3500]


def test_glyph_cnn_keeps_spatial_map():
    model = training.GlyphCNN(3500).eval()
    with torch.no_grad():
        single = model(torch.zeros(1, 1, 32, 32))
        batch = model(torch.zeros(4, 1, 32, 32))
    assert torch.isfinite(single).all()
    assert single.shape == (1, 3500)
    assert batch.shape == (4, 3500)
    params = sum(p.numel() for p in model.parameters())
    assert params < 2_000_000, f"model has {params/1e6:.2f}M parameters, budget is 2M"


def test_onnx_export_is_self_contained_and_dynamic(tmp_path):
    charset = training.build_charset(3500)
    model = training.GlyphCNN(len(charset)).eval()
    out = tmp_path / "cjk.onnx"
    info = training.export_onnx(model, charset, out)

    assert out.is_file()
    assert list(tmp_path.glob("*.onnx.data")) == []
    assert list(tmp_path.glob("*.staged")) == []
    assert info["charset_len"] == 3500

    proto = onnx.load(str(out))
    meta = {prop.key: prop.value for prop in proto.metadata_props}
    assert meta["schema"] == "unmosaic-cjk-v1"
    assert meta["charset"] == charset
    assert any(op.version == 17 for op in proto.opset_import)
    input_dims = proto.graph.input[0].type.tensor_type.shape.dim
    assert input_dims[0].dim_param == "N"
    assert [d.dim_value for d in input_dims[1:]] == [1, 32, 32]
    output_dims = proto.graph.output[0].type.tensor_type.shape.dim
    assert output_dims[0].dim_param == "N"
    assert output_dims[1].dim_value == 3500

    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    for batch in (1, 7):
        data = rng.uniform(0.0, 1.0, (batch, 1, 32, 32)).astype(np.float32)
        (logits,) = session.run(None, {"images": data})
        assert logits.shape == (batch, 3500)
        with torch.no_grad():
            expected = model(torch.from_numpy(data)).numpy()
        assert np.abs(expected - logits).max() < 2e-2
        assert np.array_equal(expected.argmax(1), logits.argmax(1)) or np.abs(expected - logits).max() < 1e-3


def test_glyph_sampler_contract():
    pytest.importorskip("training.data")
    from training.data import GlyphSampler

    charset = training.build_charset(3500)
    device = torch.device("cpu")
    sampler = GlyphSampler(charset, device, seed=17)
    images, labels = sampler.batch(8)
    training.check_batch(images, labels, 8, len(charset))
    assert images.device.type == "cpu"
    assert labels.device.type == "cpu"
    assert images.dtype == torch.float32 and labels.dtype == torch.long

    again_images, again_labels = sampler.batch(8)
    assert not torch.equal(images, again_images), "sampler must resample every call"
