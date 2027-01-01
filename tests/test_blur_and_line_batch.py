"""Independent operators, frozen failure modes and confidence invariants."""

import itertools
import string

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from unmosaic import kernel, native, raster
from unmosaic.cli import _build_parser
from unmosaic.lattice import (
    _context_shortlist, _decode_cjk_box_mean_final, _merge_cjk_slot_and_seq_positions, _render_full_line_alpha,
)
from unmosaic.mean_fit import _fit_reference
from unmosaic.paths import FONTS_DIR
from unmosaic.pipeline import solve, verify
from unmosaic.schema import DegradationSpec


@pytest.mark.parametrize("radius,passes", [(1, 3), (2, 2), (3, 4)])
def test_sliding_box_blur_is_not_a_grid(radius, passes):
    data = np.random.default_rng(179).uniform(0, 255, (2, 19, 32)).astype(np.float32)
    spec = DegradationSpec(kind="box_blur", box_radius=radius, box_passes=passes)
    expected = data.astype(np.float64)
    for _ in range(passes):
        padded = np.pad(expected, ((0, 0), (radius, radius), (radius, radius)), mode="edge")
        window = (2 * radius + 1,) * 2
        expected = np.lib.stride_tricks.sliding_window_view(padded, window, axis=(1, 2)).mean(axis=(-2, -1))
    np.testing.assert_allclose(kernel.apply_forward(data, spec), expected, atol=3e-5)
    _, weights, sigma = kernel.prepare_blur([data[0]], spec)
    assert sigma ** 2 == pytest.approx(passes * radius * (radius + 1) / 3)
    assert weights.sum() == pytest.approx(1.)
    np.testing.assert_allclose(kernel.apply_forward(data[0], spec), expected[0], atol=3e-5)


@pytest.mark.parametrize("field", ["box_radius", "box_passes"])
def test_box_parameters_must_be_positive_integers(field):
    for value in (0, -1, 1.5):
        with pytest.raises(ValueError):
            DegradationSpec(kind="box_blur", **{field: value})


def test_frosted_glass_uniform_expected_value_and_frame_order():
    y, x = np.indices((23, 39))
    image = ((x * 21 + y * 9) % 255).astype(np.float32)
    spec = DegradationSpec(kind="frosted_glass", scatter_radius=2, sigma_x=1.8)
    before = kernel.separable_gaussian_blur(image, 1.8, 1.8)
    pad = np.pad(before, 2, mode="edge")
    expected = np.mean([pad[i:i + 23, j:j + 39] for i, j in itertools.product(range(5), repeat=2)], axis=0)
    np.testing.assert_allclose(kernel.blur_expectation(image, spec), expected, atol=6e-5)
    rng = np.random.default_rng(789)
    frames = [kernel.apply_forward(image, spec, rng) for _ in range(2)]
    assert not np.array_equal(*frames)
    first, weights, sigma = kernel.prepare_blur(frames, spec)
    reverse, _, _ = kernel.prepare_blur(frames[::-1], spec)
    np.testing.assert_array_equal(first[0], reverse[0])
    assert sigma > 1.8 and weights.sum() == pytest.approx(1.)


@pytest.mark.parametrize("shape", [(1, 3, 5), (129, 21, 13)])
def test_zero_padded_rust_convolution_matches_reference(shape):
    assert hasattr(native._require_lib(), "unmosaic_blur_bank")
    bank = np.random.default_rng(70).random(shape, dtype=np.float32)
    original = bank.copy()
    for k in (kernel.gaussian_kernel_1d(2.6), np.ones(7, dtype=np.float32) / 7):
        expected = kernel.separable_filter(bank, k, k, bg=0.)
        np.testing.assert_array_equal(native.blur_bank(bank, k), expected)
    np.testing.assert_array_equal(bank, original)


@pytest.mark.parametrize("radius", [0, 2])
def test_glass_log_likelihood_matches_offset_enumeration(radius):
    spec = DegradationSpec(kind="frosted_glass", sigma_x=1.1, scatter_radius=radius, noise_std=3.)
    batch = np.random.default_rng(71).uniform(192, 213, (2, 5, 8)).astype(np.float32)
    obs = np.full((5, 8), 215., dtype=np.float64)
    scores, expected = kernel.score_frosted_glass(batch, obs, spec)
    smooth = kernel.separable_gaussian_blur(batch, 1.1, 1.1)
    y, x = np.indices(obs.shape)
    shifts = range(-radius, radius + 1)
    samples = np.stack([smooth[:, (y + a).clip(0, 4), (x + b).clip(0, 7)]
                        for a, b in itertools.product(shifts, repeat=2)])
    density = np.exp(-0.5 * ((samples - obs) / 3.) ** 2) / (3. * np.sqrt(2 * np.pi))
    np.testing.assert_allclose(scores, np.log(density.mean(axis=0)).sum(axis=(1, 2)), rtol=1e-10)
    np.testing.assert_allclose(expected, samples.mean(axis=0, dtype=np.float64), atol=3e-5)
    bad, _ = kernel.score_frosted_glass(batch, obs * 0, spec)
    assert np.isfinite(bad).all() and (bad < scores).all()


def test_glass_verify_scores_are_independent_of_mosaic_block_size(tmp_path):
    fp = FONTS_DIR / "msyh.ttc"
    clean = raster.render_line("早上好", fp, 24, 112, 46, x=10, baseline=32)
    p = tmp_path / "glass.png"
    spec = DegradationSpec(kind="frosted_glass", sigma_x=2., scatter_radius=2)
    image = kernel.apply_forward(clean, spec, np.random.default_rng(24))
    Image.fromarray(image.round().astype(np.uint8)).save(p)
    def check(block, sigma):
        return verify(p, ["晚上好", "早上好"], mode="frosted_glass", font=fp, size=24, x=10,
                      baseline=32, block=block, sigma=sigma, scatter=2).regions[0]
    first, second = check(3, 2.), check(14, 2.)
    assert first.best_text == second.best_text == "早上好"
    assert first.metrics.log_likelihood == second.metrics.log_likelihood
    assert check(3, 0.).spec.sigma_x == 0.


def test_batch_fit_and_score_match_independent_paths():
    rng = np.random.default_rng(29)
    xs, ys = np.arange(-2, 42, 3), np.arange(-1, 16, 2)
    sp = rng.random((5, 13, 11), dtype=np.float32)
    adv = np.array([3., 4.5, 4., 7.75, 3.25], dtype=np.float32)
    paths = [[0, 1, 2, 3, 4], [], [2, 0, 2], [3, 1, 0, 4]]
    obs = rng.random((3, len(ys), len(xs)), dtype=np.float32)
    fitted = native.line_batch(obs, paths, sp, adv, xs, ys, fit=True)
    scored = native.line_batch(obs, paths, sp, adv, xs, ys, fit=False)
    for i, path in enumerate(paths):
        t, sse, robust = _fit_reference(obs, path, sp, adv, xs, ys)
        np.testing.assert_allclose(fitted[i], [t.gain, t.dx, t.dy, sse, robust], atol=1e-9)
        text = "".join(map(str, path))
        _, pred = _render_full_line_alpha(text, obs[0], sp, adv, 13, 11, 0, 0, "01234", 0, 0, xs, ys, additive=True)
        assert scored[i, 3] == pytest.approx(float(np.sum((obs - pred) ** 2, dtype=np.float64)), abs=1e-10)
    with pytest.raises(ValueError):
        native.line_batch(obs, [[5]], sp, adv, xs, ys, fit=True)


@pytest.mark.parametrize("epsilon", [0., 7.168391013988566e-6, 2e-5])
def test_rust_fit_nearly_collinear_axes(epsilon):
    y, x = np.indices((14, 14))
    sp = (0.45 + 0.25 * np.sin(x + y) + epsilon * np.sin(y))[None].astype(np.float32)
    obs = sp[:, 1:-1, 1:-1] * 0.91
    adv, a = np.array([1.5], dtype=np.float32), np.arange(1, 13)
    t, sse, robust = _fit_reference(obs, [0], sp, adv, a, a)
    actual = native.line_batch(obs, [[0]], sp, adv, a, a, fit=True)[0]
    np.testing.assert_allclose(actual, [t.gain, t.dx, t.dy, sse, robust], atol=1e-6)


def test_overlapping_slot_audit_uses_reranked_neighbors():
    # Both characters contribute to the middle pixel. The preferred left
    # character must change when reranking changes the right character.
    bank = np.array([[[0., 0.]], [[0.6, 0.6]]], dtype=np.float32)
    obs = np.array([[[0.6]]], dtype=np.float32)
    _, _, _, audit = _decode_cjk_box_mean_final(
        obs, np.array([1]), np.array([0]), bank, None, 0, 0, 1., 0, 0, 2, "甲乙", np.zeros(2), {},
        model=native.MODEL_EXACT, sigma_obs=.04, sigma_pos=0., eff_lm_w=0., uni_bias=.5, box_mean_w=2)
    assert audit("甲甲")[0].argmin() == 1
    assert audit("甲乙")[0].argmin() == 0
    assert audit("乙乙")[1].argmin() == 0


def test_zero_gaussian_width_and_mismatched_frames():
    image = np.arange(32, dtype=np.float32).reshape(4, 8)
    spec = DegradationSpec(kind="gaussian_blur", sigma_x=0.)
    _, weights, sigma = kernel.prepare_blur([image], spec)
    np.testing.assert_array_equal(weights, [1.])
    assert sigma == 0.
    np.testing.assert_array_equal(kernel.blur_expectation(image, spec), image)
    with pytest.raises(ValueError, match="matching dimensions"):
        kernel.prepare_blur([image, image[:, 1:]], spec)


def test_context_pruning_matches_exhaustive_min_marginals():
    costs = [np.array([1., 2., 3.]), np.array([0., 1., 4.]), np.array([0., 2., 3.])]
    pairs = {(0, 2): 3.1, (2, 0): 3.0}
    uni = np.array([-0.2, -0.7, -0.9])
    paths = list(itertools.product(range(3), repeat=3))
    def score(path):
        return (sum(costs[i][c] - uni[c] for i, c in enumerate(path))
                - sum(pairs.get(edge, 0) for edge in zip(path, path[1:])))
    selected = _context_shortlist(costs, uni, pairs, 1., 1)
    assert [row[0] for row in selected] == list(min(paths, key=score)) == [0, 2, 0]


def test_tied_glyphs_are_not_truncated_to_a_display_limit():
    chars = "".join(chr(0x4e00 + i) for i in range(35))
    positions, honest = _merge_cjk_slot_and_seq_positions(
        chars[0], chars[0], [], [np.zeros(len(chars))], chars, native.MODEL_EXACT, 0.04)
    assert honest == "□" and set(positions[0].credible_set_95) == set(chars)


@pytest.mark.parametrize("lang,kind", itertools.product(("en", "zh"), ("gaussian", "box", "glass")))
def test_auto_blur_end_to_end(tmp_path, lang, kind):
    text, font = ("we have time", "segoeui.ttf") if lang == "en" else ("窗外下雨", "msyh.ttc")
    fp = FONTS_DIR / font
    im = Image.fromarray(raster.render_line(text, fp, 26, 204 if lang == "en" else 126,
                                           48, x=10, baseline=32, fg=10).round().astype(np.uint8))
    if kind == "box":
        for _ in range(3):
            im = im.filter(ImageFilter.BoxBlur(2))
    else:
        im = im.filter(ImageFilter.GaussianBlur(2.1))
    arr = np.asarray(im).astype(float)
    rng = np.random.default_rng(813)
    if kind == "glass":
        y, x = np.indices(arr.shape) + rng.integers(-1, 2, size=(2, *arr.shape))
        arr = arr[y.clip(0, arr.shape[0] - 1), x.clip(0, arr.shape[1] - 1)]
    p = tmp_path / "line.png"
    Image.fromarray((arr + rng.normal(0, 0.7, arr.shape)).round().clip(0, 255).astype(np.uint8)).save(p)
    reg = solve([p], lang=lang, font=fp, size=26, charset=string.ascii_lowercase + " " if lang == "en" else None).regions[0]
    assert reg.best_text.strip() == text
    assert len(reg.positions) == len(reg.best_text)
    assert all(a == "□" or a == b for a, b in zip(reg.honest_text, reg.best_text))
    if kind == "glass":
        assert reg.spec.kind == "frosted_glass" and reg.spec.scatter_radius == 1
    if kind == "box":
        ref = verify(p, [text, text[::-1]], mode="box_blur", font=fp, size=26, x=10, baseline=32,
                     box_radius=2, box_passes=3)
        assert ref.regions[0].best_text == text


def test_cli_blur_parameters():
    opts = _build_parser().parse_args(["solve", "x.png", "--mode", "box_blur", "--box-passes", "4", "--box-radius", "3"])
    assert (opts.box_radius, opts.box_passes) == (3, 4)
    for flag in ("--box-radius", "--box-passes"):
        with pytest.raises(SystemExit):
            _build_parser().parse_args(["solve", "x.png", flag, "0"])
    opts = _build_parser().parse_args(["verify", "x.png", "--mode", "frosted_glass", "--compare", "ok", "--scatter", "2"])
    assert opts.scatter == 2


@pytest.mark.parametrize("frames,cols,rows", [(1, 1, 4), (2, 5, 7), (3, 8, 17)])
def test_overlap_costs_match_explicit_cartesian_product(frames, cols, rows):
    assert hasattr(native._require_lib(), "unmosaic_overlap_scores")
    rng = np.random.default_rng(2712)
    lhs, rhs, obs = [rng.uniform(-0.1, 0.9, (n, cols, rows)).astype("f") for n in (9, 6, frames)]
    pred = (lhs[:, None] + rhs[None, :]).clip(0, 1)
    ref = np.sum((pred[:, :, None] - obs) ** 2, axis=(2, 3, 4), dtype=np.float64)
    np.testing.assert_allclose(native.overlap_scores(lhs, rhs, obs), ref, rtol=5e-7)
    with pytest.raises(ValueError):
        native.overlap_scores(lhs, rhs, obs[:, :, :-1])


def test_sparse_credible_set_retains_all_ties_even_when_top_list_is_short():
    chars = [chr(i) for i in range(0x4e00, 0x4e50)]
    scores = np.zeros(len(chars))
    _, tied, _, uncertain, credible, top = kernel.calibrate_ties(scores, chars, is_log_lik=True)
    assert tied == len(chars) and uncertain and set(credible) == set(chars) and len(top) == 12
    _, _, _, uncertain, limited, _ = kernel.calibrate_ties(scores, chars, is_log_lik=True, max_credible=1)
    assert uncertain and len(limited) == 1


def test_auto_identifies_two_pass_sliding_mean():
    from unmosaic.detect import probe_region_degradation
    clean = raster.render_line("find my keys", FONTS_DIR / "segoeui.ttf", 30, 202, 58, x=13, baseline=38)
    im = Image.fromarray(clean.round().astype(np.uint8))
    for _ in range(2):
        im = im.filter(ImageFilter.BoxBlur(3))
    spec = probe_region_degradation(np.asarray(im))
    assert (spec.kind, spec.box_radius, spec.box_passes) == ("box_blur", 3, 2)


def test_noisy_two_pass_blur_with_unknown_font_and_size(tmp_path):
    text = "find my keys"
    font = ImageFont.truetype(str(FONTS_DIR / "segoeui.ttf"), 30)
    image = Image.new("L", (188, 57), 255)
    ImageDraw.Draw(image).text((13, 36), text, font=font, fill=0, anchor="ls")
    for _ in range(2):
        image = image.filter(ImageFilter.BoxBlur(3))
    pixels = np.asarray(image, dtype=float) + np.random.default_rng(4556).normal(0, .55, (57, 188))
    path = tmp_path / "double.png"
    Image.fromarray(pixels.round().clip(0, 255).astype(np.uint8)).save(path)
    reg = solve([path], lang="en", mode="auto", charset=string.ascii_lowercase + " ").regions[0]
    assert (reg.spec.kind, reg.spec.box_radius, reg.spec.box_passes) == ("box_blur", 3, 2)
    assert reg.best_text.strip() == text


@pytest.mark.parametrize("name,text,radius,passes", [
    ("tahoma.ttf", "the cars are blue", 1, 1), ("msyh.ttc", "河水是蓝色的", 4, 3),
])
def test_box_sidelobes_can_come_from_other_pass_counts(name, text, radius, passes):
    from unmosaic.detect import probe_region_degradation
    font = ImageFont.truetype(str(FONTS_DIR / name), 30)
    image = Image.new("L", (int(font.getlength(text)) + 38, 58), 255)
    ImageDraw.Draw(image).text((17, 37), text, font=font, fill=0, anchor="ls")
    for _ in range(passes):
        image = image.filter(ImageFilter.BoxBlur(radius))
    spec = probe_region_degradation(np.asarray(image))
    assert spec.kind != "box_blur" or spec.box_passes == passes


def test_spectral_zero_alone_cannot_determine_pass_count():
    from unmosaic.detect import _double_box_radius
    width, radius = 210, 3
    freq = np.fft.rfftfreq(width) * (2 * radius + 1)
    power = np.zeros((32, len(freq)))
    power[:, (freq > .61) & (freq < .83)] = 130.
    power[:, (freq > 1.24) & (freq < 1.60)] = 12.
    for passes in (1, 2, 3):
        sigma = np.sqrt(passes * radius * (radius + 1) / 3.)
        assert _double_box_radius(power, width, 0., sigma) == (radius if passes == 2 else 0)


def test_fixed_advance_english_blur_and_custom_chinese(tmp_path):
    for lang, text, face, advance in [("en", "look", "arial.ttf", 18), ("zh", "花开", "msyh.ttc", 26)]:
        fp = FONTS_DIR / face
        clean = raster.render_line(text, fp, 26, 110, 46, x=10, baseline=32, advance=advance)
        path = tmp_path / f"{lang}.png"
        Image.fromarray(clean.round().astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.0)).save(path)
        result = solve([path], mode="gaussian_blur", lang=lang, font=fp, size=26, x=10, baseline=32,
                       count=len(text), advance=advance, sigma=2., charset=text[::-1] + (" " if lang == "zh" else "")).regions[0]
        assert result.best_text == text
        assert result.spec.kind == "gaussian_blur"


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_auto_very_smooth_ink_uses_low_frequency_bands(tmp_path, lang):
    text, name = ("明早去上班", "msyh.ttc") if lang == "zh" else ("see you at work", "segoeui.ttf")
    fp = FONTS_DIR / name
    clean = raster.render_line(text, fp, 26, 170 if lang == "zh" else 225, 62, x=18, baseline=37)
    p = tmp_path / "smooth.png"
    Image.fromarray(clean.round().astype(np.uint8)).filter(ImageFilter.GaussianBlur(4.5)).save(p)
    reg = solve([p], mode="auto", font=fp, size=26, lang=lang,
                charset=None if lang == "zh" else string.ascii_lowercase + " ").regions[0]
    assert reg.spec.sigma_x > 3.5
    assert reg.best_text.strip() == text
