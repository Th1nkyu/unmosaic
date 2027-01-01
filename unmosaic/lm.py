"""Character/bigram language prior, EN word Trie, and in-process WeChat green-bubble decoder."""

from __future__ import annotations

import gzip
import json
import math
import re
import struct
from functools import lru_cache
from pathlib import Path
from typing import Any

from unmosaic.paths import UNPIXEL_DIR, WECHAT_MOSAIC_DIR

_ZH_BIGRAM_CACHE: dict[str, float] | None = None
_EN_NGRAM_CACHE: tuple[dict[str, float], set[str], dict[str, int], float, dict[str, float], dict[str, float]] | None = None
_EN_TRIE_CACHE: dict[tuple[str, int], dict[str, Any] | None] = {}
_GREEN_TPL_CACHE: dict[str, Any] | None = None
_GREEN_EXTRA = "+＋－／＝％·＆＃＄＊"
_VALID_EN_2 = frozenset("am an as at be by do go he hi if in is it me my no of oh ok on or so to up us we tv mr ms dr id pc ai pm ad ex ox ax".split())
_EN_SLANG_PEN = frozenset("cos ain til uh um nah yep gonna wanna gotta".split())
_EN_DET = frozenset("a an the this that these those my your his her our their its some any no every each".split())
_EN_SUBJ = frozenset("i you he she it we they".split())
_EN_AUX = frozenset("is are was were be been being am do does did have has had can could will would shall should may might must".split())
_EN_PREP = frozenset("in on at to of for with from by about into over after before under between out up down off".split())
_EN_CONJ = frozenset("and or but nor yet so".split())
_EN_NEG_ADV = frozenset("not never always also just very really too only".split())
_EN_FUNC = _EN_DET | _EN_SUBJ | _EN_AUX | _EN_PREP | _EN_CONJ | _EN_NEG_ADV
_VALID_PREP_PREP = frozenset({("out", "of"), ("up", "to")})


@lru_cache(maxsize=1)
def _load_en_corpus_bigrams() -> frozenset[tuple[str, str]]:
    p = UNPIXEL_DIR / "internal" / "lang" / "corpus.txt"
    if not p.is_file():
        return frozenset()
    # Overlapping matches, without joining words across punctuation or lines.
    corpus = p.read_text(encoding="utf-8", errors="ignore").lower()
    return frozenset(re.findall(r"(?=\b([a-z]+)[ \t]+([a-z]+)\b)", corpus))


def en_word_cost(word: str, rank: int, log_z: float) -> float:
    """Unigram cost shared by Trie weight pushing and sentence rescoring."""
    penalty = 1.8 if len(word) == 1 else 2.5 if word in _EN_SLANG_PEN else 0.0
    return math.log(rank + 10.0) + log_z + penalty


def en_word_bigram_bonus(prev_w: str, curr_w: str, *, vocab: set[str] | dict[str, int] | None = None) -> float:
    """Closed-class English syntax + corpus bigram score delta (higher = more fluent)."""
    b = 0.0
    if (prev_w in _EN_SUBJ or prev_w in ("this", "that", "there")) and curr_w in _EN_AUX:
        b += 2.4
    if prev_w in _EN_AUX and curr_w in _EN_DET:
        b += 2.2
    if prev_w in _EN_AUX and curr_w in ("not", "never", "been", "being"):
        b += 2.0
    if prev_w in _EN_PREP and curr_w in _EN_DET:
        b += 2.0
    if prev_w in _EN_DET and len(curr_w) >= 3 and curr_w not in _EN_FUNC and (vocab is None or curr_w in vocab):
        b += 1.2
    if prev_w == "to" and len(curr_w) >= 2 and curr_w not in (_EN_DET | _EN_PREP):
        b += 1.4
    if (prev_w, curr_w) in _load_en_corpus_bigrams():
        b += 1.0
    if prev_w in _EN_SUBJ and curr_w in _EN_SUBJ:
        b -= 4.0
    if prev_w in _EN_DET and curr_w in _EN_DET:
        b -= 3.5
    if prev_w in _EN_DET and prev_w not in ("this", "that", "these", "those") and curr_w in (_EN_AUX | _EN_PREP):
        b -= 3.0
    if prev_w in _EN_PREP and curr_w in _EN_PREP and (prev_w, curr_w) not in _VALID_PREP_PREP:
        b -= 2.5
    if prev_w == "i" and curr_w not in (_EN_AUX | _EN_NEG_ADV) and len(curr_w) <= 3:
        b -= 2.0
    if prev_w == curr_w or (len(prev_w) == 1 and len(curr_w) == 1):
        b -= 3.0
    return b

_ZH_COMMON_BIGRAMS = {
    "明天", "今天", "昨天", "公园", "去公", "吃饭", "我们", "你们", "他们", "一起",
    "可以", "没有", "不是", "什么", "怎么", "现在", "时候", "因为", "所以", "但是",
    "已经", "如果", "知道", "觉得", "可能", "应该", "需要", "开始", "工作", "时间",
    "手机", "密码", "微信", "消息", "你好", "再见", "谢谢", "请问", "下午", "上午",
    "晚上", "早上", "电影", "回家", "下班", "上班", "朋友", "公司", "地方", "问题",
    "会议", "改到", "三点", "四点", "五点", "星期", "周六", "周日", "周一", "记得",
    "出来", "过来", "过去", "这里", "那里", "还是", "只是", "就是", "不错",
}


class LanguageModel:
    """Lightweight char unigram + bigram + word-bonus scorer backed by upstream data files."""

    def __init__(self, lang: str = "zh") -> None:
        self.lang = lang
        self._zh_unigram: dict[str, float] = {}
        self._zh_bigrams: dict[str, float] = {}
        self._zh_floor = -14.0
        self._en_unigram: dict[str, float] = {}
        self._en_bigrams: dict[str, float] = {}
        self._en_trigrams: dict[str, float] = {}
        self._en_words: set[str] = set()
        self._en_word_rank: dict[str, int] = {}
        self._en_floor = -6.5
        if lang in ("zh", "mixed", "auto"):
            self._load_zh()
        if lang in ("en", "ascii", "mixed", "auto"):
            self._load_en()

    def _load_zh(self) -> None:
        global _ZH_BIGRAM_CACHE
        chars_file: Path = WECHAT_MOSAIC_DIR / "scripts" / "data" / "chars.json"
        if not chars_file.is_file():
            return
        data = json.loads(chars_file.read_text(encoding="utf-8"))
        chars, freqs = data.get("chars", ""), data.get("freq", [])
        if len(chars) != len(freqs) or not freqs:
            return
        total = float(sum(max(1.0, float(f)) for f in freqs))
        self._zh_unigram = {ch: math.log(max(1.0, float(f)) / total) for ch, f in zip(chars, freqs)}
        self._zh_floor = min(self._zh_unigram.values()) - 3.0
        if _ZH_BIGRAM_CACHE is None:
            cache: dict[str, float] = {}
            chars_all = chars + _GREEN_EXTRA
            n_all, stride = len(chars_all), 9 * len(chars_all)
            green_bin = WECHAT_MOSAIC_DIR / "scripts" / "data" / "green.bin.gz"
            if green_bin.is_file():
                raw = gzip.decompress(green_bin.read_bytes())
                offset = 32 * stride
                if len(raw) >= offset + 5:
                    for a, b, w in struct.iter_unpack("<HHB", raw[offset : offset + 49000 * 5]):
                        if a < n_all and b < n_all:
                            cache[chars_all[a] + chars_all[b]] = w / 14.0
            _ZH_BIGRAM_CACHE = cache
        self._zh_bigrams = _ZH_BIGRAM_CACHE

    def _load_en(self) -> None:
        global _EN_NGRAM_CACHE
        if _EN_NGRAM_CACHE is None:
            vocab, word_rank, _ = _load_en_vocab_cached(10000)
            if not vocab:
                return
            uni_c: dict[str, float] = {}
            bi_c: dict[str, float] = {}
            tri_c: dict[str, float] = {}
            words = set(vocab)
            for word, rank_i in word_rank.items():
                w, padded = 1.0 / (rank_i + 5.0), f" {word} "
                for ch in word:
                    uni_c[ch] = uni_c.get(ch, 0.0) + w
                uni_c[" "] = uni_c.get(" ", 0.0) + w * 0.5
                for i in range(len(padded) - 1):
                    bi_c[padded[i : i + 2]] = bi_c.get(padded[i : i + 2], 0.0) + w
                for i in range(len(padded) - 2):
                    tri_c[padded[i : i + 3]] = tri_c.get(padded[i : i + 3], 0.0) + w
            u_tot = sum(uni_c.values()) or 1.0
            en_uni = {ch: math.log(v / u_tot) for ch, v in uni_c.items()}
            bi_ctx: dict[str, float] = {}
            for bg, v in bi_c.items():
                bi_ctx[bg[0]] = bi_ctx.get(bg[0], 0.0) + v
            tri_ctx: dict[str, float] = {}
            for tg, v in tri_c.items():
                tri_ctx[tg[:2]] = tri_ctx.get(tg[:2], 0.0) + v
            bi_lp = {bg: max(-2.0, min(2.5, math.log((v + 1e-4) / (bi_ctx.get(bg[0], 0.0) + 0.02)) + 2.8)) for bg, v in bi_c.items()}
            tri_lp = {tg: max(-1.5, min(2.0, math.log((v + 1e-4) / (tri_ctx.get(tg[:2], 0.0) + 0.02)) + 2.4)) for tg, v in tri_c.items()}
            _EN_NGRAM_CACHE = (en_uni, words, word_rank, min(en_uni.values(), default=-5.0) - 2.5, bi_lp, tri_lp)
        self._en_unigram, self._en_words, self._en_word_rank, self._en_floor, self._en_bigrams, self._en_trigrams = _EN_NGRAM_CACHE

    def unigram_logp(self, ch: str) -> float:
        if ord(ch) > 127:
            return self._zh_unigram.get(ch, self._zh_floor)
        return self._zh_unigram.get(ch, -9.0) if self.lang == "zh" else self._en_unigram.get(ch.lower(), self._en_floor)

    def bigram_logp(self, prev: str, curr: str) -> float:
        pair = prev + curr
        if ord(prev) > 127 or ord(curr) > 127:
            val = self._zh_bigrams.get(pair)
            return val * 0.25 if val is not None else (2.0 if pair in _ZH_COMMON_BIGRAMS else 0.0)
        return self._en_bigrams.get(pair.lower(), -0.8)

    def zh_association(self, pair: str) -> float:
        """Prefer specific collocations over pairs explained by common characters alone."""
        weight = self._zh_bigrams.get(pair)
        if weight is None:
            return 2.0 if pair in _ZH_COMMON_BIGRAMS else 0.0
        # The table stores quantized log frequencies, not conditional probabilities.
        # Discount the two log marginals, with a cap for rare or unseen glyphs.
        marginal = sum(max(-10.0, self.unigram_logp(ch)) for ch in pair)
        return min(5.0, max(0.15, 0.72 * weight - 0.82 * (marginal + 16.0) - 1.6))

    def zh_context_score(self, text: str) -> float:
        return (0.45 * sum(self.unigram_logp(ch) for ch in text)
                + sum(self.zh_association(text[i - 1:i + 1]) for i in range(1, len(text))))

    def trigram_logp(self, p2: str, p1: str, curr: str) -> float:
        return 0.0 if (ord(p2) > 127 or ord(p1) > 127 or ord(curr) > 127) else self._en_trigrams.get((p2 + p1 + curr).lower(), 0.0)

    def score_sequence(self, text: str) -> float:
        if not text:
            return 0.0
        score, prev2, prev = 0.0, "", ""
        for ch in text:
            score += self.unigram_logp(ch)
            if prev:
                score += self.bigram_logp(prev, ch)
            if prev2 and prev:
                score += 0.6 * self.trigram_logp(prev2, prev, ch)
            prev2, prev = prev, ch
        if self.lang in ("en", "ascii", "mixed", "auto") and self._en_words:
            for token in text.lower().split():
                clean = token.strip(".,!?;:\"'()")
                if len(clean) >= 2 and clean in self._en_words:
                    score += 1.5
        return float(score)


@lru_cache(maxsize=4)
def _load_en_vocab_cached(max_words: int = 5000) -> tuple[tuple[str, ...], dict[str, int], float]:
    freq_file: Path = UNPIXEL_DIR / "internal" / "lang" / "freq_en.txt"
    if not freq_file.is_file():
        return (), {}, 0.0
    words: list[str] = []
    seen: set[str] = set()
    for ln in freq_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        if len(words) >= max_words:
            break
        w = ln.strip().lower()
        if not (w.isalpha() and w.isascii()) or w in seen:
            continue
        if (len(w) == 1 and w not in ("a", "i")) or (len(w) == 2 and w not in _VALID_EN_2):
            continue
        seen.add(w)
        words.append(w)
    rank = {w: r for r, w in enumerate(words, start=1)}
    log_z = math.log(sum(1.0 / (r + 10.0) for r in range(1, len(words) + 1))) if words else 0.0
    return tuple(words), rank, log_z


def build_en_word_trie(charset: str, max_words: int = 5000) -> dict[str, Any] | None:
    """Build and cache a weight-pushed CSR word Trie from unpixel's freq_en.txt."""
    import numpy as np

    key = (charset, int(max_words))
    if key in _EN_TRIE_CACHE:
        return _EN_TRIE_CACHE[key]
    words, _rank, log_z = _load_en_vocab_cached(max_words)
    if not words or " " not in charset or not all(chr(c) in charset for c in range(ord("a"), ord("z") + 1)):
        _EN_TRIE_CACHE[key] = None
        return None
    cmap = {ch: i for i, ch in enumerate(charset)}
    children: list[dict[str, int]] = [{}]
    word_cost_l: list[float] = [-1.0]
    for r, w in enumerate(words, start=1):
        u = 0
        for ch in w:
            v = children[u].get(ch)
            if v is None:
                v = len(children)
                children[u][ch] = v
                children.append({})
                word_cost_l.append(-1.0)
            u = v
        word_cost_l[u] = en_word_cost(w, r, log_z)
    n_nodes = len(children)
    min_cost_l = [math.inf] * n_nodes
    for u in range(n_nodes - 1, -1, -1):
        mc = word_cost_l[u] if word_cost_l[u] >= 0.0 else math.inf
        for v in children[u].values():
            if min_cost_l[v] < mc:
                mc = min_cost_l[v]
        min_cost_l[u] = mc if math.isfinite(mc) else 0.0
    edge_off, edge_ch, edge_to = [0], [], []
    for u, ch_map in enumerate(children):
        for ch, v in sorted(ch_map.items()):
            edge_ch.append(cmap[ch])
            edge_to.append(v)
            if u == 0 and ch.upper() in cmap and ch.upper() != ch:
                edge_ch.append(cmap[ch.upper()])
                edge_to.append(v)
        edge_off.append(len(edge_ch))
    trie = {
        "edge_off": np.asarray(edge_off, dtype=np.int32), "edge_ch": np.asarray(edge_ch, dtype=np.int32),
        "edge_to": np.asarray(edge_to, dtype=np.int32), "word_cost": np.asarray(word_cost_l, dtype=np.float32),
        "min_cost": np.asarray(min_cost_l, dtype=np.float32), "space_id": int(cmap[" "]),
        "n_nodes": int(n_nodes), "n_words": int(len(words)),
    }
    _EN_TRIE_CACHE[key] = trie
    return trie


def en_word_nll(text: str, max_words: int = 5000) -> float:
    """Return Zipfian word-level NLL over whitespace tokens using freq_en.txt."""
    if not text:
        return 0.0
    words, rank, log_z = _load_en_vocab_cached(max_words)
    if not words:
        return 0.0
    oov = math.log(len(words) + 100.0) + log_z + 2.0
    total, prev_tok = 0.0, ""
    for tok in text.lower().split():
        r = rank.get(tok)
        total += en_word_cost(tok, r, log_z) if r is not None else oov
        if prev_tok:
            total -= en_word_bigram_bonus(prev_tok, tok, vocab=rank)
        prev_tok = tok
    return float(total)


def _load_green_templates() -> dict[str, Any] | None:
    global _GREEN_TPL_CACHE
    if _GREEN_TPL_CACHE is not None:
        return _GREEN_TPL_CACHE
    import numpy as np

    chars_file = WECHAT_MOSAIC_DIR / "scripts" / "data" / "chars.json"
    green_bin = WECHAT_MOSAIC_DIR / "scripts" / "data" / "green.bin.gz"
    if not chars_file.is_file() or not green_bin.is_file():
        return None
    data = json.loads(chars_file.read_text(encoding="utf-8"))
    base, freqs = data.get("chars", ""), data.get("freq", [])
    raw = gzip.decompress(green_bin.read_bytes())
    chars = base + _GREEN_EXTRA
    n_c, stride = len(chars), 9 * len(chars)
    if len(base) != 6016 or len(raw) < 32 * stride:
        return None
    lut = (np.arange(256, dtype=np.float32) / 18.25) ** 2
    tpl = lut[np.frombuffer(raw[: 32 * stride], dtype=np.uint8)].reshape(2, 16, n_c, 9)
    weights = np.array([6.0 if (i < 9 or i >= len(base)) else math.log(5000000.0 / (float(freqs[i] if i < len(freqs) else 0) + 150.0)) for i in range(n_c)], dtype=np.float32)
    pairs: list[dict[int, float]] = [{} for _ in range(n_c)]
    for a, b, w in struct.iter_unpack("<HHB", raw[32 * stride : 32 * stride + 49000 * 5]):
        if a < n_c and b < n_c:
            pairs[a][b] = w / 14.0
    _GREEN_TPL_CACHE = {"chars": chars, "tpl": tpl, "weights": weights, "pairs": pairs, "n_c": n_c}
    return _GREEN_TPL_CACHE


def solve_wechat_green_inproc(rgb_full: Any, box: Any, spec: Any) -> Any | None:
    """Vectorized in-process WeChat green-bubble decoder (reuses green.bin.gz, zero Node.js)."""
    import numpy as np

    from unmosaic.schema import CandidateResult, PositionInfo, RegionResult, ResidualMetrics, SlotCandidate

    td = _load_green_templates()
    if td is None or rgb_full.ndim != 3 or rgb_full.shape[2] < 3:
        return None
    h, w = rgb_full.shape[:2]
    pad = int(round(max(float(spec.block_x), 10.0) * 0.6))
    x0, y0, x1, y1 = max(0, int(box.x) - pad), max(0, int(box.y) - pad), min(w, int(box.x + box.w) + pad), min(h, int(box.y + box.h) + pad)
    if x1 - x0 < 12 or y1 - y0 < 10:
        return None
    arr = rgb_full[..., :3].astype(np.float32)
    g = arr[..., 1]
    valid = (g >= 58.0) & (g <= 248.0) & (np.abs(arr[..., 0] - (g * 0.609 + 9.7)) < 11.0) & (np.abs(arr[..., 2] - (g * 0.618 + 9.45)) < 11.0)
    inten = np.where(valid, np.maximum(0.0, 242.0 - g), -1.0)
    sub_i = inten[y0:y1, x0:x1]
    if int(np.count_nonzero(sub_i > 9.0)) < 40:
        return None
    dx = np.where((sub_i[:, 1:] >= 0) & (sub_i[:, :-1] >= 0), np.minimum(30.0, np.abs(sub_i[:, 1:] - sub_i[:, :-1])), 0.0)
    dy = np.where((sub_i[1:, :] >= 0) & (sub_i[:-1, :] >= 0), np.minimum(30.0, np.abs(sub_i[1:, :] - sub_i[:-1, :])), 0.0)
    xx, yy = np.zeros(w, dtype=np.float64), np.zeros(h, dtype=np.float64)
    xx[x0 + 1 : x1] = np.where(dx >= 3.0, dx, 0.0).sum(axis=0)
    yy[y0 + 1 : y1] = np.where(dy >= 3.0, dy, 0.0).sum(axis=1)

    def _phase(prof: np.ndarray, lo: int, hi: int, b: int) -> tuple[int, float]:
        hist = np.bincount(np.arange(lo, hi) % b, weights=prof[lo:hi], minlength=b).astype(np.float64)
        sm = hist + 0.22 * (np.roll(hist, 1) + np.roll(hist, -1))
        off = int(np.argmax(sm))
        return off, float(sm[off]) / max(float(hist.sum()), 1.0)

    best_g = max(
        (
            (0.67 * sx + 0.33 * sy) * (1.0 + 0.1 * math.log(b / 18.0)) + (0.035 if b == 18 else 0.0),
            b, ox, oy, 0.67 * sx + 0.33 * sy,
        )
        for b in range(7, 49) for ox, sx in (_phase(xx, x0, x1, b),) for oy, sy in (_phase(yy, y0, y1, b),)
    )
    _, b, ox, oy, qual = best_g
    if qual < 0.32 or b < 14:
        return None
    half, rad = int(b * 0.5), max(1, int(b * 0.32))
    xb, yb = ox + ((x0 - ox + half) // b) * b - b, oy + ((y0 - oy + half) // b) * b - b
    nx, ny = int(math.ceil((x1 - xb - half) / b)) + 1, int(math.ceil((y1 - yb - half) / b)) + 1
    if ny < 3 or nx < 3:
        return None
    grid = np.zeros((ny, nx), dtype=np.float32)
    for j in range(ny):
        u, d = max(0, yb + j * b + half - rad), min(h, yb + j * b + half + rad)
        for i in range(nx):
            l, r = max(0, xb + i * b + half - rad), min(w, xb + i * b + half + rad)
            patch = inten[u:d, l:r]
            pv = patch[patch >= 0].astype(np.int32)
            if pv.size:
                cnt = np.bincount(pv, minlength=256)
                mode = int(np.argmax(cnt))
                if cnt[mode] >= 0.18 * patch.size:
                    grid[j, i] = max(0.0, float(mode) - 0.5)
    rowmass = grid[:, 1 : nx - 1].sum(axis=1)
    yc = 1 + int(np.argmax(rowmass[1 : ny - 1] + 0.4 * (rowmass[: ny - 2] + rowmass[2:])))
    row3 = grid[yc - 1 : yc + 2, :]
    col_sum = row3.sum(axis=0)
    act = np.where(col_sum >= 10.0)[0]
    if act.size < 2 or int(np.count_nonzero(col_sum >= 40.0)) < 1:
        return None
    left, right = int(act[0]), int(act[-1])
    span = right - left + 1
    count = span // 2
    if count < 1 or abs(span - count * 2) > 3:
        return None
    phases = (
        np.array([0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 13.5, 14, 14.5, 15, 16, 17], dtype=np.float32),
        np.array([0, 2, 4, 6, 8, 10, 10.5, 11, 11.5, 12, 12.5, 13, 13.5, 14, 14.5, 15], dtype=np.float32),
    )
    tpl, weights, pairs, chars, n_c = td["tpl"], td["weights"], td["pairs"], td["chars"], td["n_c"]
    lookup_cache: dict[int, np.ndarray] = {}

    def _lookup(model: int, off: float) -> np.ndarray:
        key = model * 200 + int(round(2.0 * off))
        if key in lookup_cache:
            return lookup_cache[key]
        pts = phases[model]
        j = min(int(np.searchsorted(pts[1:], off, side="right")), 15)
        mix = 0.0 if j == 15 else float(np.clip((off - pts[j]) / (pts[j + 1] - pts[j]), 0.0, 1.0))
        out = tpl[model, j] if (j == 15 or mix <= 1e-6) else (tpl[model, j] * (1.0 - mix) + tpl[model, j + 1] * mix)
        lookup_cache[key] = out
        return out

    ratio = float(rowmass[yc + 1]) / (float(rowmass[yc - 1]) + 0.001)
    models = (1,) if ratio < 0.33 else ((0,) if ratio > 0.62 else (0, 1))
    starts = sorted({left, right - count * 2} | ({left + 1} if span > 2 * count + 1 else set()))
    cfgs: list[tuple[np.ndarray, int, list[float]]] = []
    for org in starts:
        t = np.zeros((count * 2 + 1, 3), dtype=np.float32)
        src_end = min(nx, max(0, org + count * 2 + 1))
        if org >= 0 and src_end > org:
            t[: src_end - org] = row3[:, org:src_end].T
        seps = {i for i in range(1, count - 1) if float(t[2 * i + 1 : 2 * i + 3].sum()) < 145.0}
        for mdl in models:
            for xp in phases[mdl]:
                for delta in (0.0, 0.5):
                    if delta > 0 and float(xp) + (count - 1) * delta > 18.5 and not seps:
                        continue
                    for adj in ((0.0, -2.5, -2.0, -3.0) if (delta and seps) else (0.0,)):
                        offs, cur = [], float(xp)
                        for i in range(count):
                            offs.append(cur)
                            cur += delta + (adj if i in seps else 0.0)
                        if min(offs) >= -1.0 and max(offs) <= 19.0:
                            cfgs.append((t, mdl, offs))
    if not cfgs:
        return None

    def _decode(t: np.ndarray, mdl: int, offs: list[float], limit: int, beam: int) -> tuple[float, np.ndarray, list[np.ndarray]]:
        qs = [_lookup(mdl, o) for o in offs]
        cands_l: list[np.ndarray] = []
        backs: list[np.ndarray] = []
        costs = last = None
        for i in range(count):
            z, u = qs[i], 2 * i
            d_l, d_c, d_r = z[:, 0:3] - t[u], z[:, 3:6] - t[u + 1], z[:, 6:9] - t[u + 2]
            ctr = (d_c * d_c).sum(axis=1) + 6.0 * weights
            ml = (d_l * d_l).sum(axis=1) if i == 0 else (np.maximum(0.0, d_l) ** 2).sum(axis=1)
            mr = (d_r * d_r).sum(axis=1) if i == count - 1 else (np.maximum(0.0, d_r) ** 2).sum(axis=1)
            lim = min(limit, n_c)
            cut = np.argpartition(ctr + ml + mr, lim - 1)[:lim]
            cands_l.append(cut)
            z_cut = z[cut]
            dl_c, dr_c, ctr_c = z_cut[:, 0:3] - t[u], z_cut[:, 6:9] - t[u + 2], ctr[cut]
            tail_r = (dr_c * dr_c).sum(axis=1) if i == count - 1 else 0.0
            if i == 0:
                nxt, prev = ctr_c + (dl_c * dl_c).sum(axis=1) + tail_r, np.zeros(lim, dtype=np.int32)
            else:
                b_ids = last[: min(beam, len(last))]
                prior = cands_l[i - 1][b_ids]
                diff = dl_c[None, :, :] + qs[i - 1][prior, 6:9][:, None, :]
                mat = costs[b_ids][:, None] + (diff * diff).sum(axis=2)
                cut_pos = {int(k): lj for lj, k in enumerate(cut)}
                for bi, l_id in enumerate(prior):
                    for k_id, w_bg in pairs[int(l_id)].items():
                        lj = cut_pos.get(k_id)
                        if lj is not None:
                            mat[bi, lj] -= 5.0 * w_bg
                best_b = np.argmin(mat, axis=0)
                nxt, prev = ctr_c + mat[best_b, np.arange(lim)] + tail_r, b_ids[best_b]
            backs.append(prev)
            costs, last = nxt, np.argsort(nxt)
        pick = np.zeros(count, dtype=np.int32)
        idx = int(last[0])
        for j in range(count - 1, -1, -1):
            pick[j], idx = int(cands_l[j][idx]), int(backs[j][idx])
        return float(costs[last[0]]), pick, qs

    scan = sorted(((_decode(t, m, o, 110, 38)[0], t, m, o) for t, m, o in cfgs), key=lambda x: x[0])
    (_val, pick, qs), t_win, _mdl, _offs = min(((_decode(t, m, o, 440, 130), t, m, o) for _, t, m, o in scan[:6]), key=lambda x: x[0][0])
    resid = -t_win.copy()
    for i in range(count):
        resid[2 * i : 2 * i + 3] += qs[i][int(pick[i])].reshape(3, 3)
    err = float(np.mean(np.abs(resid)))
    if err > 5.0:
        return None
    text = "".join(chars[int(k)] for k in pick)
    phys_chars, positions, honest_chars = [], [], []
    for i in range(count):
        z, bp = qs[i], int(pick[i])
        p_err = ((resid[2 * i : 2 * i + 3].reshape(1, 9) - z[bp : bp + 1] + z) ** 2).sum(axis=1)
        phys_best = int(np.argmin(p_err))
        phys_chars.append(chars[phys_best])
        tot_r = p_err + 6.0 * weights
        if i > 0:
            for k_id, w_bg in pairs[int(pick[i - 1])].items():
                tot_r[k_id] -= 5.0 * w_bg
        if i + 1 < count:
            nxt_id = int(pick[i + 1])
            for k_id in range(n_c):
                w_bg = pairs[k_id].get(nxt_id)
                if w_bg:
                    tot_r[k_id] -= 5.0 * w_bg
        top5 = np.argsort(tot_r)[:5]
        gap = float(tot_r[top5[1]] - tot_r[top5[0]]) if len(top5) > 1 else 1e3
        is_unc = bool(err > 3.0 and gap < 25.0)
        disp = "□" if is_unc else chars[bp]
        honest_chars.append(disp)
        positions.append(PositionInfo(
            index=i, best_char=chars[bp], phys_char=chars[phys_best], display_char=disp,
            tied_best=1 if gap > 1.0 else 2, local_gap=round(gap, 3), is_uncertain=is_unc,
            credible_set_95=[chars[int(k)] for k in top5],
            top=[SlotCandidate(char=chars[int(k)], score=round(float(tot_r[k]), 3)) for k in top5],
        ))
    return RegionResult(
        region_id=1, box=box, spec=spec, engine="unmosaic.green_inproc",
        best_text=text, phys_only_text="".join(phys_chars), honest_text="".join(honest_chars),
        metrics=ResidualMetrics(rmse=round(err, 4), mae=round(err, 4), max_err=round(float(np.max(np.abs(resid))), 4)),
        positions=positions,
        candidates=[CandidateResult(text=text, score=round(err, 4), engine="unmosaic.green_inproc", note=f"block={b},q={qual:.2f}")],
        notes=["green_inproc=true", f"block={b}", f"err={err:.3f}"],
    )
