import numpy as np

from tools.exact_search_oracle import exhaustive_physical_rank
from unmosaic.native import dp_variable_width, has_native_core


def test_exhaustive_oracle_ranks_exact_render_first():
    charset = "ab"
    sprites = np.zeros((2, 3, 3), dtype=np.float32)
    sprites[0, 1, 0] = 1.0
    sprites[1, 1, 1] = 1.0
    advances = np.asarray([2.0, 2.0], dtype=np.float32)
    xs_rel = np.arange(5, dtype=np.int32)
    ys_rel = np.asarray([0], dtype=np.int32)

    target = np.zeros((1, 5), dtype=np.float32)
    target[0, 0] = 1.0
    target[0, 3] = 1.0

    ranked = exhaustive_physical_rank(
        target[None, ...], xs_rel, ys_rel, sprites, advances,
        base_y=1, x_pad=0, charset=charset, sx0=0, br=0, max_len=2,
    )

    assert ranked[0][1] == "ab"
    assert ranked[0][0] == 0.0
    assert len(ranked) == 2 + 4



def test_native_point_dp_matches_oracle_on_tiny_exact_case():
    if not has_native_core():
        import pytest
        pytest.skip("native Rust core is not built")

    charset = "ab"
    sprites = np.zeros((2, 3, 3), dtype=np.float32)
    sprites[0, 1, 0] = 1.0
    sprites[1, 1, 2] = 1.0
    advances = np.asarray([2.0, 2.0], dtype=np.float32)
    xs_rel = np.arange(5, dtype=np.int32)
    ys_rel = np.asarray([0], dtype=np.int32)
    target = np.zeros((1, 5), dtype=np.float32)
    target[0, 0] = 1.0
    target[0, 4] = 1.0
    obs = target[None, ...]

    oracle = exhaustive_physical_rank(
        obs, xs_rel, ys_rel, sprites, advances,
        base_y=1, x_pad=0, charset=charset, sx0=0, br=0, max_len=2,
    )
    native = dp_variable_width(
        obs, xs_rel, ys_rel, sprites, advances, 1, 0, 0, 0,
        model=0, q=2, k_keep=1, top_k=32, max_len=2,
    )
    native_texts = ["".join(charset[i] for i in ids) for _, _, ids, _ in native]
    assert oracle[0] == (0.0, "ab")
    assert "ab" in native_texts, f"oracle winner absent from native paths: {native_texts}"



def test_native_point_dp_recovers_all_two_character_synthetic_lines():
    if not has_native_core():
        import pytest
        pytest.skip("native Rust core is not built")

    charset = "ab"
    sprites = np.zeros((2, 3, 3), dtype=np.float32)
    sprites[0, 1, 0] = 1.0
    sprites[1, 1, 2] = 1.0
    advances = np.asarray([2.0, 2.0], dtype=np.float32)
    xs_rel = np.arange(7, dtype=np.int32)
    ys_rel = np.asarray([0], dtype=np.int32)

    from unmosaic.lattice import _render_full_line_alpha

    for expected in ("aa", "ab", "ba", "bb"):
        _, rendered = _render_full_line_alpha(
            expected, np.zeros((1, 7), dtype=np.float32),
            sprites, advances, 3, 3, 1, 0, charset, 0.0, 0.0,
            xs_rel, ys_rel,
        )
        obs = rendered[None, ...]
        oracle = exhaustive_physical_rank(
            obs, xs_rel, ys_rel, sprites, advances,
            base_y=1, x_pad=0, charset=charset, sx0=0, br=0, max_len=2,
        )
        best_sse = oracle[0][0]
        exact_minimizers = {text for score, text in oracle if abs(score - best_sse) <= 1e-9}
        assert expected in exact_minimizers, (expected, oracle[:3])
        assert best_sse == 0.0, (expected, oracle[:3])

        native = dp_variable_width(
            obs, xs_rel, ys_rel, sprites, advances, 1, 0, 0, 0,
            model=0, q=2, k_keep=2, top_k=32, max_len=2,
        )
        native_texts = ["".join(charset[i] for i in ids) for _, _, ids, _ in native]
        assert expected in native_texts, (
            f"native point-DP missed {expected!r}; returned {native_texts}"
        )



def test_native_trie_dp_recovers_synthetic_two_character_words():
    if not has_native_core():
        import pytest
        pytest.skip("native Rust core is not built")

    from unmosaic.lattice import _render_full_line_alpha
    from unmosaic.native import dp_trie_variable_width

    charset = "ab"
    sprites = np.zeros((2, 3, 3), dtype=np.float32)
    sprites[0, 1, 0] = 1.0
    sprites[1, 1, 2] = 1.0
    advances = np.asarray([2.0, 2.0], dtype=np.float32)
    xs_rel = np.arange(7, dtype=np.int32)
    ys_rel = np.asarray([0], dtype=np.int32)
    trie = {
        "edge_off": np.asarray([0, 2, 4, 6, 6, 6, 6, 6], dtype=np.int32),
        "edge_ch": np.asarray([0, 1, 0, 1, 0, 1], dtype=np.int32),
        "edge_to": np.asarray([1, 2, 3, 4, 5, 6], dtype=np.int32),
        "word_cost": np.asarray([-1, -1, -1, 0, 0, 0, 0], dtype=np.float32),
        "min_cost": np.zeros(7, dtype=np.float32),
        "space_id": -1,
        "n_nodes": 7,
    }

    for expected in ("aa", "ab", "ba", "bb"):
        _, rendered = _render_full_line_alpha(
            expected, np.zeros((1, 7), dtype=np.float32),
            sprites, advances, 3, 3, 1, 0, charset, 0.0, 0.0,
            xs_rel, ys_rel,
        )
        obs = rendered[None, ...]
        native = dp_trie_variable_width(
            obs, xs_rel, ys_rel, sprites, advances, 1, 0, 0, 0, trie,
            model=0, q=2, lm_scale=0.0, beam_k=32, top_k=32, max_len=2,
        )
        native_texts = ["".join(charset[i] for i in ids) for _, _, ids, _ in native]
        assert expected in native_texts, (
            f"native Trie DP missed {expected!r}; returned {native_texts}"
        )
