"""Thin character/bigram language prior reusing upstream wechat-mosaic and unpixel lexicons."""

from __future__ import annotations

import gzip
import json
import math
import struct
from pathlib import Path
from typing import Any

from unmosaic.paths import UNPIXEL_DIR, WECHAT_MOSAIC_DIR

_ZH_BIGRAM_CACHE: dict[str, float] | None = None
_EN_NGRAM_CACHE: tuple[dict[str, float], set[str], dict[str, int], float, dict[str, float], dict[str, float]] | None = None
_EN_TRIE_CACHE: dict[tuple[str, int], dict[str, Any] | None] = {}

_ZH_COMMON_BIGRAMS = {
    "明天", "今天", "昨天", "公园", "去公", "吃饭", "我们", "你们", "他们", "一起",
    "可以", "没有", "不是", "什么", "怎么", "现在", "时候", "因为", "所以", "但是",
    "已经", "如果", "知道", "觉得", "可能", "应该", "需要", "开始", "工作", "时间",
    "手机", "密码", "微信", "消息", "你好", "再见", "谢谢", "请问", "下午", "上午",
    "晚上", "早上", "电影", "回家", "下班", "上班", "朋友", "公司", "地方", "问题",
    "会议", "改到", "三点", "四点", "五点", "星期", "周六", "周日", "周一", "记得",
    "出来", "过来", "过去", "这里", "那里", "还是", "只是", "就是", "还是", "不错",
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
        chars = data.get("chars", "")
        freqs = data.get("freq", [])
        if len(chars) != len(freqs) or not freqs:
            return
        total = float(sum(max(1.0, float(f)) for f in freqs))
        for ch, f in zip(chars, freqs):
            p = max(1.0, float(f)) / total
            self._zh_unigram[ch] = math.log(p)
        self._zh_floor = min(self._zh_unigram.values()) - 3.0
        if _ZH_BIGRAM_CACHE is None:
            cache: dict[str, float] = {}
            # green.bin.gz layout: 32 phases * 9 * (6016 + 11) bytes, then 49,000 <HHB (a, b, weight) bigram records.
            extra = "+＋－／＝％·＆＃＄＊"
            chars_all = chars + extra
            n_all = len(chars_all)
            stride = 9 * n_all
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
            freq_file: Path = UNPIXEL_DIR / "internal" / "lang" / "freq_en.txt"
            if not freq_file.is_file():
                return
            lines = [ln.strip().lower() for ln in freq_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            uni_c: dict[str, float] = {}
            bi_c: dict[str, float] = {}
            tri_c: dict[str, float] = {}
            words: set[str] = set()
            word_rank: dict[str, int] = {}
            rank_i = 0
            for raw_word in lines[:10000]:
                if not (raw_word.isalpha() and raw_word.isascii()):
                    continue
                if len(raw_word) == 1 and raw_word not in ("a", "i"):
                    continue
                if raw_word in words:
                    continue
                rank_i += 1
                word = raw_word
                words.add(word)
                word_rank[word] = rank_i
                w = 1.0 / (rank_i + 5.0)
                padded = f" {word} "
                for ch in word:
                    uni_c[ch] = uni_c.get(ch, 0.0) + w
                uni_c[" "] = uni_c.get(" ", 0.0) + w * 0.5
                for i in range(len(padded) - 1):
                    bg = padded[i : i + 2]
                    bi_c[bg] = bi_c.get(bg, 0.0) + w
                for i in range(len(padded) - 2):
                    tg = padded[i : i + 3]
                    tri_c[tg] = tri_c.get(tg, 0.0) + w
            u_tot = sum(uni_c.values()) or 1.0
            en_uni = {ch: math.log(v / u_tot) for ch, v in uni_c.items()}
            en_floor = min(en_uni.values(), default=-5.0) - 2.5
            bi_ctx: dict[str, float] = {}
            for bg, v in bi_c.items():
                bi_ctx[bg[0]] = bi_ctx.get(bg[0], 0.0) + v
            bi_lp = {bg: max(-2.0, min(2.5, math.log((v + 1e-4) / (bi_ctx.get(bg[0], 0.0) + 0.02)) + 2.8)) for bg, v in bi_c.items()}
            tri_ctx: dict[str, float] = {}
            for tg, v in tri_c.items():
                tri_ctx[tg[:2]] = tri_ctx.get(tg[:2], 0.0) + v
            tri_lp = {tg: max(-1.5, min(2.0, math.log((v + 1e-4) / (tri_ctx.get(tg[:2], 0.0) + 0.02)) + 2.4)) for tg, v in tri_c.items()}
            _EN_NGRAM_CACHE = (en_uni, words, word_rank, en_floor, bi_lp, tri_lp)
        self._en_unigram, self._en_words, self._en_word_rank, self._en_floor, self._en_bigrams, self._en_trigrams = _EN_NGRAM_CACHE

    def unigram_logp(self, ch: str) -> float:
        if ord(ch) > 127:
            return self._zh_unigram.get(ch, self._zh_floor)
        lc = ch.lower()
        if self.lang == "zh":
            return self._zh_unigram.get(ch, -9.0)
        return self._en_unigram.get(lc, self._en_floor)

    def bigram_logp(self, prev: str, curr: str) -> float:
        pair = prev + curr
        if ord(prev) > 127 or ord(curr) > 127:
            val = self._zh_bigrams.get(pair)
            if val is not None:
                return val * 0.25
            return 2.0 if pair in _ZH_COMMON_BIGRAMS else 0.0
        return self._en_bigrams.get(pair.lower(), -0.8)

    def trigram_logp(self, p2: str, p1: str, curr: str) -> float:
        if ord(p2) > 127 or ord(p1) > 127 or ord(curr) > 127:
            return 0.0
        return self._en_trigrams.get((p2 + p1 + curr).lower(), 0.0)

    def score_sequence(self, text: str) -> float:
        if not text:
            return 0.0
        score = 0.0
        prev2 = ""
        prev = ""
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


def _load_en_vocab(max_words: int = 5000) -> list[str]:
    freq_file: Path = UNPIXEL_DIR / "internal" / "lang" / "freq_en.txt"
    if not freq_file.is_file():
        return []
    lines = [ln.strip().lower() for ln in freq_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    words: list[str] = []
    seen: set[str] = set()
    for w in lines:
        if len(words) >= max_words:
            break
        if not (w.isalpha() and w.isascii()):
            continue
        if len(w) == 1 and w not in ("a", "i"):
            continue
        if w in seen:
            continue
        seen.add(w)
        words.append(w)
    return words


def build_en_word_trie(charset: str, max_words: int = 5000) -> dict[str, Any] | None:
    """Build and cache a weight-pushed CSR word Trie from unpixel's freq_en.txt."""
    import numpy as np

    key = (charset, int(max_words))
    if key in _EN_TRIE_CACHE:
        return _EN_TRIE_CACHE[key]
    if " " not in charset or not all(chr(c) in charset for c in range(ord("a"), ord("z") + 1)):
        _EN_TRIE_CACHE[key] = None
        return None
    words = _load_en_vocab(max_words)
    if not words:
        _EN_TRIE_CACHE[key] = None
        return None

    cmap = {ch: i for i, ch in enumerate(charset)}
    z = sum(1.0 / (r + 10.0) for r in range(1, len(words) + 1))
    log_z = math.log(z)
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
        word_cost_l[u] = math.log(r + 10.0) + log_z + (1.8 if len(w) == 1 else 0.0)

    n_nodes = len(children)
    min_cost_l = [math.inf] * n_nodes
    for u in range(n_nodes - 1, -1, -1):
        mc = word_cost_l[u] if word_cost_l[u] >= 0.0 else math.inf
        for v in children[u].values():
            if min_cost_l[v] < mc:
                mc = min_cost_l[v]
        min_cost_l[u] = mc if math.isfinite(mc) else 0.0

    edge_off: list[int] = [0]
    edge_ch: list[int] = []
    edge_to: list[int] = []
    for u, ch_map in enumerate(children):
        items = sorted(ch_map.items())
        for ch, v in items:
            edge_ch.append(cmap[ch])
            edge_to.append(v)
            if u == 0:
                uc = ch.upper()
                if uc in cmap and uc != ch:
                    edge_ch.append(cmap[uc])
                    edge_to.append(v)
        edge_off.append(len(edge_ch))

    trie = {
        "edge_off": np.asarray(edge_off, dtype=np.int32),
        "edge_ch": np.asarray(edge_ch, dtype=np.int32),
        "edge_to": np.asarray(edge_to, dtype=np.int32),
        "word_cost": np.asarray(word_cost_l, dtype=np.float32),
        "min_cost": np.asarray(min_cost_l, dtype=np.float32),
        "space_id": int(cmap[" "]),
        "n_nodes": int(n_nodes),
        "n_words": int(len(words)),
    }
    _EN_TRIE_CACHE[key] = trie
    return trie


def en_word_nll(text: str, max_words: int = 5000) -> float:
    """Return Zipfian word-level NLL over whitespace tokens using freq_en.txt."""
    if not text:
        return 0.0
    words = _load_en_vocab(max_words)
    if not words:
        return 0.0
    rank = {w: r for r, w in enumerate(words, start=1)}
    z = sum(1.0 / (r + 10.0) for r in range(1, len(words) + 1))
    log_z = math.log(z)
    oov = math.log(len(words) + 100.0) + log_z + 2.0
    total = 0.0
    prev_tok = ""
    for tok in text.lower().split():
        r = rank.get(tok)
        if r is not None:
            total += math.log(r + 10.0) + log_z + (1.8 if len(tok) == 1 else 0.0)
        else:
            total += oov
        if prev_tok and (tok == prev_tok or (len(tok) == 1 and len(prev_tok) == 1)):
            total += 3.0
        prev_tok = tok
    return float(total)
