"""Thin character/bigram language prior reusing upstream wechat-mosaic and unpixel lexicons."""

from __future__ import annotations

import gzip
import json
import math
import struct
from pathlib import Path

from unmosaic.paths import UNPIXEL_DIR, WECHAT_MOSAIC_DIR

_ZH_BIGRAM_CACHE: dict[str, float] | None = None
_EN_NGRAM_CACHE: tuple[dict[str, float], set[str], float, dict[str, float], dict[str, float]] | None = None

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
            for rank, word in enumerate(lines[:10000], start=1):
                words.add(word)
                w = 1.0 / (rank + 5.0)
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
            _EN_NGRAM_CACHE = (en_uni, words, en_floor, bi_lp, tri_lp)
        self._en_unigram, self._en_words, self._en_floor, self._en_bigrams, self._en_trigrams = _EN_NGRAM_CACHE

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
