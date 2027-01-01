from pathlib import Path
import time

import numpy as np

from unmosaic.lm import LanguageModel
from unmosaic.paths import resolve_font
from unmosaic.raster import build_glyph_bank, get_alphabet, get_variants, render_line


def test_alphabet_and_variants_delegate_to_mosaic_lens():
    common = get_alphabet("common")
    assert len(common) == 3755
    assert "明" in common and "天" in common
    ascii_set = get_alphabet("ascii")
    assert "a" in ascii_set and "Z" in ascii_set and "0" in ascii_set
    full = get_alphabet("full")
    assert len(full) == 20992
    v = get_variants("發票")
    assert len(v) >= 1
    assert any(item["char"] == "發" and "发" in item["simplified"] for item in v)


def test_render_line_all_three_backends():
    zh_font = resolve_font("zh")
    for backend in ("freetype", "pillow", "directwrite"):
        img = render_line(
            "明天",
            zh_font,
            size=32,
            width=96,
            height=48,
            x=8.0,
            baseline=36.0,
            advance=32.0,
            fg=0,
            bg=255,
            backend=backend,
        )
        assert img.shape == (48, 96)
        assert img.dtype == np.float32
        # Background white, strokes dark
        assert float(img[0, 0]) > 240.0
        assert float(img.min()) < 100.0


def test_subpixel_calibration_does_not_shift_subsequent_lines():
    from unmosaic.raster import RenderParams, render_sprite_bank

    fp = resolve_font("en", explicit="arial")
    original = render_line("text", fp, 15, 80, 36, x=13, baseline=18)
    render_sprite_bank(fp, 15, "text", params=RenderParams(subpixel_dx=0.35))
    np.testing.assert_array_equal(render_line("text", fp, 15, 80, 36, x=13, baseline=18), original)


def test_build_glyph_bank_caches_locally():
    zh_font = resolve_font("zh")
    chars = "明天去公园你好世界"
    kept1, bank1 = build_glyph_bank(
        chars, zh_font, size=32, cell_w=36, cell_h=40, x_off=2.0, baseline=32.0, backend="freetype", use_cache=True
    )
    assert kept1 == list(chars)
    assert bank1.shape == (len(chars), 40, 36)
    t0 = time.perf_counter()
    kept2, bank2 = build_glyph_bank(
        chars, zh_font, size=32, cell_w=36, cell_h=40, x_off=2.0, baseline=32.0, backend="freetype", use_cache=True
    )
    dt = time.perf_counter() - t0
    assert kept2 == kept1
    assert np.array_equal(bank1, bank2)
    assert dt < 0.5


def test_language_model_zh_and_en():
    zh_lm = LanguageModel("zh")
    assert zh_lm.score_sequence("明天去公园") > zh_lm.score_sequence("㬼齾爩麤龗")

    en_lm = LanguageModel("en")
    assert en_lm.score_sequence("the quick") > en_lm.score_sequence("qxj kzvpq")


def test_en_corpus_bigrams_trigrams_and_rescorer():
    from unmosaic.rescorer import LocalNGramRescorer

    en_lm = LanguageModel("en")
    assert en_lm.bigram_logp("h", "e") > en_lm.bigram_logp("q", "z")
    assert en_lm.bigram_logp("l", "l") > en_lm.bigram_logp("x", "q")
    assert en_lm.trigram_logp("t", "h", "e") > 0.0
    assert en_lm.trigram_logp("明", "天", "去") == 0.0

    rescorer = LocalNGramRescorer()
    s_good, s_bad = rescorer.score_candidates(["hello world", "xqzjk wprld"], lang="en")
    assert s_good > s_bad + 10.0


def test_en_word_trie_vocab_and_weight_pushing():
    from unmosaic.lm import build_en_word_trie, en_word_nll

    cs = "abcdefghijklmnopqrstuvwxyz0123456789 "
    trie = build_en_word_trie(cs, max_words=5000)
    assert trie is not None
    assert trie["n_words"] == 5000

    e_off = trie["edge_off"]
    e_ch = trie["edge_ch"]
    e_to = trie["edge_to"]
    w_cost = trie["word_cost"]
    m_cost = trie["min_cost"]
    cmap = {ch: i for i, ch in enumerate(cs)}

    def _lookup(word: str) -> float:
        u = 0
        for ch in word:
            cid = cmap[ch]
            found = -1
            for ei in range(int(e_off[u]), int(e_off[u + 1])):
                if int(e_ch[ei]) == cid:
                    found = int(e_to[ei])
                    break
            if found < 0:
                return -1.0
            u = found
        return float(w_cost[u])

    assert _lookup("test") >= 0.0
    assert _lookup("example") >= 0.0
    assert _lookup("a") >= 0.0
    assert _lookup("i") >= 0.0
    rank = LanguageModel("en")._en_word_rank
    for word in ("is", "it", "to", "cos", "a"):
        assert word in rank
        assert abs(_lookup(word) - en_word_nll(word)) < 1e-5
    for bad in ("l", "s", "t", "lt", "lf", "ll"):
        assert _lookup(bad) < 0.0 and bad not in rank

    for u in range(trie["n_nodes"]):
        if float(w_cost[u]) >= 0.0:
            assert float(w_cost[u]) + 1e-6 >= float(m_cost[u])
        for ei in range(int(e_off[u]), int(e_off[u + 1])):
            v = int(e_to[ei])
            assert float(m_cost[v]) + 1e-6 >= float(m_cost[u])
