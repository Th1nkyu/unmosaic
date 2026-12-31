"""Thin character/bigram language prior reusing upstream wechat-mosaic and unpixel lexicons."""

from __future__ import annotations

import gzip
import json
import math
import struct
from pathlib import Path

from unmosaic.paths import UNPIXEL_DIR, WECHAT_MOSAIC_DIR

_ZH_BIGRAM_CACHE: dict[str, float] | None = None

_EN_COMMON_BIGRAMS = {
    "th": 2.4, "he": 2.3, "in": 2.0, "er": 1.9, "an": 1.9, "re": 1.8, "on": 1.7,
    "at": 1.7, "en": 1.6, "nd": 1.6, "ti": 1.6, "es": 1.6, "or": 1.6, "te": 1.5,
    "of": 1.5, "ed": 1.5, "is": 1.5, "it": 1.5, "al": 1.4, "ar": 1.4, "st": 1.4,
    "to": 1.4, "nt": 1.4, "ng": 1.3, "se": 1.3, "ha": 1.3, "as": 1.3, "ou": 1.3,
    "io": 1.3, "le": 1.3, "ve": 1.2, "co": 1.2, "me": 1.2, "de": 1.2, "hi": 1.2,
    "ri": 1.2, "ro": 1.2, "ic": 1.2, "ne": 1.2, "ea": 1.2, "ra": 1.2, "ce": 1.2,
    "qu": 2.5, "ui": 1.4, "ck": 1.6, " e": 1.0, " t": 1.5, " a": 1.3, " o": 1.0,
    "s ": 1.2, "e ": 1.4, "d ": 1.1, "t ": 1.1, "n ": 1.0,
}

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
        freq_file: Path = UNPIXEL_DIR / "internal" / "lang" / "freq_en.txt"
        if not freq_file.is_file():
            return
        lines = [ln.strip().lower() for ln in freq_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        counts: dict[str, float] = {}
        for rank, word in enumerate(lines[:10000], start=1):
            self._en_words.add(word)
            w = 1.0 / (rank + 5.0)
            for ch in word:
                counts[ch] = counts.get(ch, 0.0) + w
            counts[" "] = counts.get(" ", 0.0) + w * 0.5
        total = sum(counts.values()) or 1.0
        for ch, v in counts.items():
            self._en_unigram[ch] = math.log(v / total)
        self._en_floor = min(self._en_unigram.values(), default=-5.0) - 2.5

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
        return _EN_COMMON_BIGRAMS.get(pair.lower(), 0.0)

    def score_sequence(self, text: str) -> float:
        if not text:
            return 0.0
        score = 0.0
        prev = ""
        for ch in text:
            score += self.unigram_logp(ch)
            if prev:
                score += self.bigram_logp(prev, ch)
            prev = ch
        if self.lang in ("en", "ascii", "mixed", "auto") and self._en_words:
            for token in text.lower().split():
                clean = token.strip(".,!?;:\"'()")
                if len(clean) >= 2 and clean in self._en_words:
                    score += 1.5
        return float(score)
