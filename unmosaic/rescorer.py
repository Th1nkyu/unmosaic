"""Pluggable lattice rescorer with hard physical residual gating and honest posterior masking."""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Protocol
import urllib.error
import urllib.request

from unmosaic.lm import LanguageModel
from unmosaic.paths import WECHAT_MOSAIC_DIR

_EN_TRANSITION_UNIGRAM = -3.8
_DIGIT_UNIGRAM = -3.2
_PUNCT_UNIGRAM = -3.5
_HEX_CHARS = set("0123456789abcdefABCDEF")
_VOWELS = set("aeiouAEIOU")


class SentenceRescorer(Protocol):
    name: str

    def score_candidates(self, candidates: list[str], *, lang: str) -> list[float]: ...


class NullRescorer:
    name = "null"

    def score_candidates(self, candidates: list[str], *, lang: str) -> list[float]:
        return [0.0 for _ in candidates]


def _load_local_ascii_terms() -> set[str]:
    path = WECHAT_MOSAIC_DIR / "scripts" / "data" / "local-terms.txt"
    if not path.is_file():
        return set()
    terms: set[str] = set()
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if len(line) <= 12 and all(32 <= ord(ch) <= 126 for ch in line):
            terms.add(line.lower())
            if len(terms) >= 100:
                break
    return terms


_EN_WORD_LOG_Z = math.log(sum(1.0 / (j + 10.0) for j in range(1, 10001)))
_TOKEN_RUN_RE = re.compile(r"[\u0080-\uffff]|[A-Za-z0-9]+| +|[^A-Za-z0-9 \u0080-\uffff]+")


class LocalNGramRescorer:
    """Offline lightweight unigram + 49k WeChat bigram + Zipfian English word-NLL scorer."""

    name = "local_ngram"

    def __init__(self) -> None:
        self._lm = LanguageModel("mixed")
        self._local_terms = _load_local_ascii_terms()

    def score_text(self, text: str, *, lang: str = "auto") -> float:
        if not text:
            return 0.0
        lm = self._lm
        use_en_words = lang in ("en", "ascii", "mixed", "auto") and bool(lm._en_word_rank)
        score = 0.0
        prev_cjk = ""
        prev_en_tok = ""
        tokens = list(_TOKEN_RUN_RE.finditer(text))
        for ti, m in enumerate(tokens):
            seg = m.group(0)
            if ord(seg[0]) > 127:
                score += lm._zh_unigram.get(seg, lm._zh_floor)
                if prev_cjk:
                    score += lm.bigram_logp(prev_cjk, seg)
                prev_cjk = seg
                prev_en_tok = ""
                continue
            prev_cjk = ""
            if seg[0] == " ":
                if ti == 0 or ti == len(tokens) - 1:
                    score += -2.0 * len(seg)
                elif len(seg) > 1:
                    score += -2.0 * (len(seg) - 1)
                continue
            if seg[0].isalnum():
                low = seg.lower()
                if use_en_words and low in lm._en_word_rank:
                    r = lm._en_word_rank[low]
                    score -= math.log(float(r) + 10.0) + _EN_WORD_LOG_Z
                    if len(low) == 1:
                        score -= 1.8
                    if prev_en_tok and (low == prev_en_tok or (len(low) == 1 and len(prev_en_tok) == 1)):
                        score -= 3.0
                    prev_en_tok = low
                    continue
                # OOV ASCII token: char n-grams + penalty (digits stay light for mixed chat like "明天3点").
                p2 = ""
                p1 = ""
                for ch in seg:
                    if ch.isdigit():
                        score += _DIGIT_UNIGRAM
                    elif ch.isalpha():
                        score += lm._en_unigram.get(ch.lower(), _EN_TRANSITION_UNIGRAM)
                    else:
                        score += _PUNCT_UNIGRAM
                    if p1:
                        score += lm.bigram_logp(p1, ch)
                        if p2:
                            score += 0.6 * lm.trigram_logp(p2, p1, ch)
                    p2, p1 = p1, ch
                if use_en_words and not low.isdigit():
                    score += -7.5 if low in self._local_terms else -11.5
                prev_en_tok = ""
                continue
            score += _PUNCT_UNIGRAM * len(seg)
            prev_en_tok = ""
        return float(score)

    def score_candidates(self, candidates: list[str], *, lang: str) -> list[float]:
        return [self.score_text(c, lang=lang) for c in candidates]


class OpenAICompatibleRescorer:
    """Stdlib-HTTP sentence LM rescorer (/completions logprobs with /chat/completions fallback)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 8.0,
    ) -> None:
        raw = base_url.rstrip("/")
        self.base_url = raw if raw.endswith("/v1") else f"{raw}/v1"
        self.model = model
        self.api_key = api_key
        self.timeout = float(timeout)
        self.name = f"openai_compat:{model}"

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}{path}", data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("HTTP response JSON must be an object")
        return data

    def _score_via_completions(self, candidates: list[str]) -> list[float]:
        scores: list[float] = []
        for text in candidates:
            data = self._post_json(
                "/completions",
                {
                    "model": self.model,
                    "prompt": text,
                    "max_tokens": 0,
                    "echo": True,
                    "logprobs": 0,
                },
            )
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError("Missing choices in /completions response")
            lp = choices[0].get("logprobs")
            tok_lps = lp.get("token_logprobs") if isinstance(lp, dict) else None
            if not isinstance(tok_lps, list):
                raise ValueError("Missing token_logprobs in /completions response")
            vals = [float(v) for v in tok_lps if v is not None and math.isfinite(float(v))]
            scores.append(float(sum(vals)))
        return scores

    def _score_via_chat(self, candidates: list[str], *, lang: str) -> list[float]:
        listed = "\n".join(f"{i}: {json.dumps(c, ensure_ascii=False)}" for i, c in enumerate(candidates))
        prompt = (
            f"Score the naturalness of each candidate ({lang}) as a JSON array of {len(candidates)} floats "
            "between -20 and 0 (higher is more natural). Return ONLY the JSON array.\n"
            f"{listed}"
        )
        data = self._post_json(
            "/chat/completions",
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
            },
        )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Missing choices in /chat/completions response")
        content = choices[0].get("message", {}).get("content", "")
        if not isinstance(content, str):
            raise ValueError("Invalid chat content")
        m = re.search(r"\[[^\]]*\]", content, flags=re.S)
        if not m:
            raise ValueError("No JSON array found in chat response")
        arr = json.loads(m.group(0))
        if not isinstance(arr, list) or len(arr) != len(candidates):
            raise ValueError("Chat score array length mismatch")
        out = [float(v) for v in arr]
        if any(not math.isfinite(v) for v in out):
            raise ValueError("Non-finite score in chat response")
        return out

    def score_candidates(self, candidates: list[str], *, lang: str) -> list[float]:
        if not candidates:
            return []
        try:
            return self._score_via_completions(candidates)
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404, 405, 501):
                return self._score_via_chat(candidates, lang=lang)
            raise
        except ValueError:
            return self._score_via_chat(candidates, lang=lang)


def _is_high_entropy_charset(charset: str | None) -> bool:
    if not charset:
        return False
    uniq = set(charset)
    if any(ord(ch) > 127 for ch in uniq):
        return False
    if uniq.issubset(_HEX_CHARS):
        return True
    if all(ch.isdigit() for ch in uniq):
        return True
    if " " not in uniq and len(uniq) <= 20 and len(uniq & _VOWELS) <= 1:
        return True
    return False


def build_rescorer(
    *,
    lm_url: str | None = None,
    lm_model: str | None = None,
    api_key: str | None = None,
    lm_weight: float = 0.2,
    charset: str | None = None,
) -> SentenceRescorer:
    """Select NullRescorer (0-LM/hex), OpenAICompatibleRescorer, or default LocalNGramRescorer."""
    if lm_weight <= 0.0 or _is_high_entropy_charset(charset):
        return NullRescorer()
    url = lm_url or os.environ.get("UNMOSAIC_LM_URL", "").strip()
    model = lm_model or os.environ.get("UNMOSAIC_LM_MODEL", "").strip()
    key = api_key or os.environ.get("UNMOSAIC_LM_API_KEY", "").strip() or None
    if url:
        return OpenAICompatibleRescorer(url, model or "default", api_key=key)
    return LocalNGramRescorer()


def compute_honest_text(ranked: list[dict[str, Any]], *, cred_mass: float = 0.95, min_top_prob: float = 0.80) -> str:
    """Mask any character position whose 95% credible set has > 1 char or top prob < 0.80."""
    if not ranked:
        return ""
    best_text = str(ranked[0]["text"])
    if not best_text:
        return ""
    same_len = [c for c in ranked if len(str(c["text"])) == len(best_text)]
    if not same_len:
        return best_text
    total_w = sum(max(0.0, float(c.get("prob", 0.0))) for c in same_len)
    if total_w <= 0.0:
        return "□" * len(best_text)

    out_chars: list[str] = []
    for pos in range(len(best_text)):
        mass: dict[str, float] = {}
        for c in same_len:
            ch = str(c["text"])[pos]
            mass[ch] = mass.get(ch, 0.0) + max(0.0, float(c.get("prob", 0.0))) / total_w
        items = sorted(mass.items(), key=lambda kv: -kv[1])
        cum = 0.0
        cred_cnt = 0
        for _, p in items:
            cum += p
            cred_cnt += 1
            if cum >= cred_mass:
                break
        if cred_cnt > 1 or items[0][1] < min_top_prob:
            out_chars.append("□")
        else:
            out_chars.append(items[0][0])
    return "".join(out_chars)


def rescore_with_physical_gate(
    candidates: list[dict[str, Any]],
    *,
    model: str | int,
    n_active_blocks: int,
    lm_weight: float,
    rescorer: SentenceRescorer,
    lang: str = "auto",
    phys_gate: float | None = None,
    notes: list[str] | None = None,
) -> tuple[list[dict[str, Any]], str, float]:
    """Enforce hard raw-physical gate before LM rescoring and return (ranked, honest_text, gate_used)."""
    if not candidates:
        return [], "", 0.0
    is_sse = model in ("exact", 0)
    n_act = max(1, int(n_active_blocks))

    enriched: list[dict[str, Any]] = []
    for c in candidates:
        item = dict(c)
        phys = float(item["phys_cost"])
        if is_sse:
            rmse = float(item["alpha_rmse"]) if "alpha_rmse" in item else math.sqrt(max(0.0, phys) / n_act)
            item["alpha_rmse"] = rmse
        enriched.append(item)

    if is_sse:
        best_metric = min(float(c["alpha_rmse"]) for c in enriched)
        gate_used = float(phys_gate) if phys_gate is not None else max(0.02, 0.08 * best_metric)
        gated = [c for c in enriched if float(c["alpha_rmse"]) <= best_metric + gate_used + 1e-9]
        # Scale LM log-prob to Gaussian-equivalent RMSE^2 units so LM breaks ties without overriding physical mismatch.
        sig_eq = max(0.005, best_metric)
        eff_lm_w = float(lm_weight) * (2.0 * sig_eq * sig_eq) / float(n_act)
        temp = 0.0072
    else:
        best_metric = min(float(c["phys_cost"]) for c in enriched)
        gate_used = float(phys_gate) if phys_gate is not None else min(12.0, max(2.0, 0.35 * n_act))
        gated = [c for c in enriched if float(c["phys_cost"]) <= best_metric + gate_used + 1e-9]
        eff_lm_w = float(lm_weight)
        temp = 1.0

    if not gated:
        return [], "", gate_used

    texts = [str(c["text"]) for c in gated]
    if eff_lm_w == 0.0 or isinstance(rescorer, NullRescorer):
        lm_scores = [0.0 for _ in texts]
    else:
        try:
            lm_scores = rescorer.score_candidates(texts, lang=lang)
            if len(lm_scores) != len(texts):
                raise ValueError(f"Expected {len(texts)} scores, got {len(lm_scores)}")
        except Exception as exc:
            if notes is not None:
                notes.append(f"rescorer_fallback=local_ngram ({type(exc).__name__}: {exc})")
            lm_scores = LocalNGramRescorer().score_candidates(texts, lang=lang)

    for item, lm_s in zip(gated, lm_scores):
        lm_f = float(lm_s)
        item["lm_score"] = lm_f
        base_cost = (float(item["alpha_rmse"]) ** 2) if is_sse else float(item["phys_cost"])
        item["total_cost"] = base_cost - eff_lm_w * lm_f

    min_tot = min(float(c["total_cost"]) for c in gated)
    weights = [math.exp(max(-80.0, -(float(c["total_cost"]) - min_tot) / temp)) for c in gated]
    z = sum(weights) or 1.0
    for item, w in zip(gated, weights):
        item["prob"] = w / z

    gated.sort(key=lambda c: float(c["total_cost"]))
    honest = compute_honest_text(gated)
    return gated, honest, gate_used
