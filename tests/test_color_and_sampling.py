"""End-to-end checks for color projection and information lost in sparse grids."""

import string

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from unmosaic.color import ink_axis
from unmosaic.detect import probe_region_degradation
from unmosaic.grid import extract_active_alpha_grids
from unmosaic.kernel import apply_forward
from unmosaic.lattice import solve_cjk_or_mixed_lattice
from unmosaic.paths import FONTS_DIR
from unmosaic.pipeline import solve, verify
from unmosaic.raster import render_line
from unmosaic.schema import DegradationSpec


def test_color_axis_retains_equal_luminance_and_rejects_conflicting_colors():
    field = np.full((32, 96, 3), (180, 40, 130), dtype=np.uint8)
    field[8:24, 15:30] = (30, 125, 87)
    axis = ink_axis(field)
    assert axis is not None
    assert axis.project(field, axis.peak)[13, 20] < 1
    np.testing.assert_allclose(axis.ink_rgb(axis.peak), [30, 125, 87], atol=1)
    field[8:24, 50:65] = (250, 125, 220)
    assert ink_axis(field) is None
    assert ink_axis(np.zeros((16, 16, 3), dtype=np.uint8)) is None


@pytest.mark.parametrize("lang,kind", [("en", "mean"), ("zh", "blur")])
def test_colored_line_round_trip(tmp_path, lang, kind):
    text, font = ("turn off the light", "arial.ttf") if lang == "en" else ("请把窗户关上", "msyh.ttc")
    fp = FONTS_DIR / font
    bg, fg = ((190, 44, 150), (35, 145, 85)) if lang == "en" else ((176,) * 3, (132,) * 3)
    canvas = Image.new("RGB", (312, 84), bg)
    ImageDraw.Draw(canvas).text((36, 56), text, font=ImageFont.truetype(str(fp), 26), anchor="ls", fill=fg)
    if kind == "mean":
        cells = np.asarray(canvas).reshape(14, 6, 52, 6, 3).mean(axis=(1, 3))
        canvas = Image.fromarray(cells.round().astype(np.uint8).repeat(6, 0).repeat(6, 1))
    else:
        canvas = canvas.filter(ImageFilter.GaussianBlur(2.1))
    path = tmp_path / "color.png"
    canvas.save(path)
    result = solve([path], font=fp, size=26, lang=lang,
                   charset=string.ascii_lowercase + " " if lang == "en" else None).regions[0]
    assert result.best_text.strip() == text
    assert result.raw_engine_meta["color_fit"]["background_rgb"] == list(bg)
    if lang == "zh":
        verified = verify(path, [text[::-1], text], font=fp, size=26, x=36, baseline=56)
        assert verified.regions[0].best_text == text


def test_terminal_partial_cell_uses_its_own_center():
    spec = DegradationSpec(kind="point_sample", block_x=14, block_y=14)
    obs = np.full((52, 56), 255, dtype=np.float32)
    obs[14:28, 14:28] = 0
    _, xs, ys, _, _ = extract_active_alpha_grids([obs], spec, keep_blank=True)
    np.testing.assert_array_equal(xs, [-14, 0, 14, 28])
    np.testing.assert_array_equal(ys, [-14, 0, 14, 26])


def test_sparse_point_sampling_keeps_the_original_cell_positions():
    text, fp = "外面下雨了", FONTS_DIR / "simhei.ttf"
    image = render_line(text, fp, 38, 217, 52, 13, 45, 39)
    spec = DegradationSpec(kind="point_sample", block_x=14, block_y=14, offset_x=8)
    reg, _ = solve_cjk_or_mixed_lattice([apply_forward(image, spec).round()], spec,
                                        font_paths=[fp], size=38, count=len(text))
    assert reg.best_text == text
    assert reg.metrics.rmse < 0.01
    assert reg.positions[2].is_uncertain
    assert text[2] in reg.positions[2].credible_set_95


def test_joint_point_frames_keep_remaining_ties_and_ignore_duplicates():
    fp, text, b = FONTS_DIR / "simsun.ttc", "楼下开了新店", 19
    image = render_line(text, fp, 37, 254, 47, x=6, baseline=39, advance=39)
    spec = DegradationSpec(kind="point_sample", block_x=b, block_y=b)
    frames = [apply_forward(image, DegradationSpec(kind="point_sample", block_x=b, block_y=b,
              offset_x=x, offset_y=y)).round() for x, y in [(6, 14), (12, 7), (18, 1)]]
    result, _ = solve_cjk_or_mixed_lattice(frames + [frames[0]], spec, font_paths=[fp], size=37, count=6)
    assert len(result.raw_engine_meta["point_phases"]) == 3
    assert len(result.raw_engine_meta["frame_specs"]) == 4
    assert result.metrics.rmse < .01
    assert result.honest_text == "楼下开□新店"
    assert text[3] in result.positions[3].credible_set_95
    assert any(item.text == text for item in result.candidates)

    # Conflicting observations at one phase cannot be treated as a
    # second independent grid or silently averaged with the other phases.
    conflict = frames[0].copy()
    conflict[0, 0] = 254
    fallback, _ = solve_cjk_or_mixed_lattice(frames + [conflict], spec, font_paths=[fp], size=37, count=6)
    assert "first_frame_only=true" in fallback.notes
    assert fallback.honest_text == "□" * 6
    assert all(p.is_uncertain for p in fallback.positions)


def test_auto_glass_recognizes_large_displacements():
    image = Image.new("L", (256, 78), 255)
    font = ImageFont.truetype(str(FONTS_DIR / "arial.ttf"), 26)
    ImageDraw.Draw(image).text((25, 22), "it is cold today", font=font, fill=0)
    source = np.asarray(image.filter(ImageFilter.GaussianBlur(3.4)))
    rng = np.random.default_rng(121)
    y, x = np.indices(source.shape) + rng.integers(-4, 5, size=(2, *source.shape))
    frame = source[y.clip(0, 77), x.clip(0, 255)] + rng.normal(0., 2., source.shape)
    spec = probe_region_degradation(frame.clip(0, 255).round())
    assert spec.kind == "frosted_glass"
    assert 3 <= spec.scatter_radius <= 5 and spec.sigma_x > 1.5
