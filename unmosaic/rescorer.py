"""Pluggable lattice rescorer with hard physical residual gating and honest posterior masking."""

from __future__ import annotations

import json, math, os, re, urllib.error, urllib.request
from typing import Any, Protocol

from unmosaic.lm import LanguageModel, en_word_bigram_bonus, en_word_cost
from unmosaic.paths import WECHAT_MOSAIC_DIR

_EN_TRANSITION_UNIGRAM, _DIGIT_UNIGRAM, _PUNCT_UNIGRAM = -3.8, -3.2, -3.5
_HEX_CHARS, _VOWELS = set("0123456789abcdefABCDEF"), set("aeiouAEIOU")
_EN_WORD_LOG_Z = math.log(sum(1.0 / (j + 10.0) for j in range(1, 10001)))
_TOKEN_RUN_RE = re.compile(r"[\u0080-\uffff]|[A-Za-z0-9]+| +|[^A-Za-z0-9 \u0080-\uffff]+")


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
        if line and not line.startswith("#") and len(line) <= 12 and all(32 <= ord(c) <= 126 for c in line):
            terms.add(line.lower())
            if len(terms) >= 100:
                break
    return terms


class LocalNGramRescorer:
    """Offline lightweight unigram + 49k WeChat bigram + Zipfian English word-NLL scorer."""
    name = "local_ngram"

    def __init__(self) -> None:
        self._lm = LanguageModel("mixed")
        self._local_terms = _load_local_ascii_terms()

    def score_text(self, text: str, *, lang: str = "auto") -> float:
        if not text:
            return 0.0
        lm, use_en = self._lm, lang in ("en", "ascii", "mixed", "auto") and bool(self._lm._en_word_rank)
        if lang == "zh" and all(ord(ch) > 127 for ch in text):
            return lm.zh_context_score(text)
        score, prev_cjk, prev_en = 0.0, "", ""
        tokens = list(_TOKEN_RUN_RE.finditer(text))
        for ti, m in enumerate(tokens):
            seg = m.group(0)
            if ord(seg[0]) > 127:
                score += lm._zh_unigram.get(seg, lm._zh_floor) + (lm.bigram_logp(prev_cjk, seg) if prev_cjk else 0.0)
                prev_cjk, prev_en = seg, ""
                continue
            prev_cjk = ""
            if seg[0] == " ":
                score += -2.0 * (len(seg) if (ti == 0 or ti == len(tokens) - 1) else max(0, len(seg) - 1))
                continue
            if seg[0].isalnum():
                low = seg.lower()
                if use_en and low in lm._en_word_rank:
                    score -= en_word_cost(low, lm._en_word_rank[low], _EN_WORD_LOG_Z)
                    if prev_en:
                        score += en_word_bigram_bonus(prev_en, low, vocab=lm._en_word_rank)
                    prev_en = low
                    continue
                p2 = p1 = ""
                for ch in seg:
                    score += _DIGIT_UNIGRAM if ch.isdigit() else (lm._en_unigram.get(ch.lower(), _EN_TRANSITION_UNIGRAM) if ch.isalpha() else _PUNCT_UNIGRAM)
                    if p1:
                        score += lm.bigram_logp(p1, ch) + (0.6 * lm.trigram_logp(p2, p1, ch) if p2 else 0.0)
                    p2, p1 = p1, ch
                if use_en and not low.isdigit():
                    score += -7.5 if low in self._local_terms else -11.5
                prev_en = ""
                continue
            score += _PUNCT_UNIGRAM * len(seg)
            prev_en = ""
        return float(score)

    def score_candidates(self, candidates: list[str], *, lang: str) -> list[float]:
        return [self.score_text(c, lang=lang) for c in candidates]


class OpenAICompatibleRescorer:
    """Stdlib-HTTP sentence LM rescorer (/completions logprobs with /chat/completions fallback)."""
    def __init__(self, base_url: str, model: str, *, api_key: str | None = None, timeout: float = 8.0) -> None:
        raw = base_url.rstrip("/")
        self.base_url = raw if raw.endswith("/v1") else f"{raw}/v1"
        self.model, self.api_key, self.timeout, self.name = model, api_key, float(timeout), f"openai_compat:{model}"

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})}
        req = urllib.request.Request(f"{self.base_url}{path}", data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("HTTP response JSON must be an object")
        return data

    def _score_via_completions(self, candidates: list[str]) -> list[float]:
        out: list[float] = []
        for text in candidates:
            choices = self._post_json("/completions", {"model": self.model, "prompt": text, "max_tokens": 0, "echo": True, "logprobs": 0}).get("choices")
            tok_lps = choices[0].get("logprobs", {}).get("token_logprobs") if (isinstance(choices, list) and choices and isinstance(choices[0].get("logprobs"), dict)) else None
            if not isinstance(tok_lps, list):
                raise ValueError("Missing token_logprobs in /completions response")
            out.append(float(sum(float(v) for v in tok_lps if v is not None and math.isfinite(float(v)))))
        return out

    def _score_via_chat(self, candidates: list[str], *, lang: str) -> list[float]:
        listed = "\n".join(f"{i}: {json.dumps(c, ensure_ascii=False)}" for i, c in enumerate(candidates))
        prompt = f"Score the naturalness of each candidate ({lang}) as a JSON array of {len(candidates)} floats between -20 and 0 (higher is more natural). Return ONLY the JSON array.\n{listed}"
        choices = self._post_json("/chat/completions", {"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0}).get("choices")
        content = choices[0].get("message", {}).get("content", "") if (isinstance(choices, list) and choices) else ""
        m = re.search(r"\[[^\]]*\]", content, flags=re.S) if isinstance(content, str) else None
        arr = json.loads(m.group(0)) if m else None
        if not isinstance(arr, list) or len(arr) != len(candidates) or any(not math.isfinite(float(v)) for v in arr):
            raise ValueError("Invalid chat score response")
        return [float(v) for v in arr]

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
    if any(ord(c) > 127 for c in uniq):
        return False
    return uniq.issubset(_HEX_CHARS) or all(c.isdigit() for c in uniq) or (" " not in uniq and len(uniq) <= 20 and len(uniq & _VOWELS) <= 1)


def build_rescorer(*, lm_url: str | None = None, lm_model: str | None = None, api_key: str | None = None, lm_weight: float = 0.2, charset: str | None = None) -> SentenceRescorer:
    """Select NullRescorer (0-LM/hex), OpenAICompatibleRescorer, or default LocalNGramRescorer."""
    if lm_weight <= 0.0 or _is_high_entropy_charset(charset):
        return NullRescorer()
    url = lm_url or os.environ.get("UNMOSAIC_LM_URL", "").strip()
    if url:
        return OpenAICompatibleRescorer(url, lm_model or os.environ.get("UNMOSAIC_LM_MODEL", "").strip() or "default", api_key=api_key or os.environ.get("UNMOSAIC_LM_API_KEY", "").strip() or None)
    return LocalNGramRescorer()


def compute_honest_text(ranked: list[dict[str, Any]], *, cred_mass: float = 0.95, min_top_prob: float = 0.80) -> str:
    """Mask any character position whose 95% credible set has > 1 char or top prob < 0.80."""
    if not ranked or not ranked[0].get("text"):
        return ""
    best_text = str(ranked[0]["text"])
    same_len = [c for c in ranked if len(str(c["text"])) == len(best_text)]
    if not same_len:
        return best_text
    total_w = sum(max(0.0, float(c.get("prob", 0.0))) for c in same_len)
    if total_w <= 0.0:
        return "□" * len(best_text)
    out: list[str] = []
    for pos in range(len(best_text)):
        mass: dict[str, float] = {}
        for c in same_len:
            ch = str(c["text"])[pos]
            mass[ch] = mass.get(ch, 0.0) + max(0.0, float(c.get("prob", 0.0))) / total_w
        items = sorted(mass.items(), key=lambda kv: -kv[1])
        cum, cnt = 0.0, 0
        for _, p in items:
            cum += p
            cnt += 1
            if cum >= cred_mass:
                break
        out.append("□" if (cnt > 1 or items[0][1] < min_top_prob) else items[0][0])
    return "".join(out)


def rescore_with_physical_gate(
    candidates: list[dict[str, Any]], *, model: str | int, n_active_blocks: int, lm_weight: float,
    rescorer: SentenceRescorer, lang: str = "auto", phys_gate: float | None = None, notes: list[str] | None = None,
    posterior_sigma: float | None = None,
) -> tuple[list[dict[str, Any]], str, float]:
    """Enforce hard raw-physical gate before LM rescoring and return (ranked, honest_text, gate_used)."""
    if not candidates:
        return [], "", 0.0
    is_sse, n_act = model in ("exact", 0), max(1, int(n_active_blocks))
    enriched = [{**c, **({"alpha_rmse": float(c["alpha_rmse"]) if "alpha_rmse" in c else math.sqrt(max(0.0, float(c["phys_cost"])) / n_act)} if is_sse else {})} for c in candidates]
    if is_sse:
        best_m = min(float(c["alpha_rmse"]) for c in enriched)
        gate_used = float(phys_gate) if phys_gate is not None else max(0.02, 0.08 * best_m)
        gated = [c for c in enriched if float(c["alpha_rmse"]) <= best_m + gate_used + 1e-9]
        sig_eq = max(0.005, best_m)
        eff_lm_w, temp = float(lm_weight) * (2.0 * sig_eq * sig_eq) / float(n_act), 0.0072
        if posterior_sigma is not None:
            # Scores here use mean squared error. Temperature only changes
            # posterior mass, never the physical gate or the ordering.
            temp = 2.0 * max(1e-6, posterior_sigma) ** 2 / n_act
    else:
        best_m = min(float(c["phys_cost"]) for c in enriched)
        gate_used = float(phys_gate) if phys_gate is not None else min(12.0, max(2.0, 0.35 * n_act))
        gated = [c for c in enriched if float(c["phys_cost"]) <= best_m + gate_used + 1e-9]
        eff_lm_w, temp = float(lm_weight), 1.0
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
        item["lm_score"] = float(lm_s)
        physical = float(item["phys_cost"])
        if is_sse:
            physical = float(item.get("observation_mse", float(item["alpha_rmse"]) ** 2))
        # A second view of the same pixels may rank admissible paths. It must
        # never affect the physical cutoff, the residual or its reported units.
        item["total_cost"] = physical + float(item.get("visual_cost", 0.0)) - eff_lm_w * float(lm_s)
    min_tot = min(float(c["total_cost"]) for c in gated)
    weights = [math.exp(max(-80.0, -(float(c["total_cost"]) - min_tot) / temp)) for c in gated]
    z = sum(weights) or 1.0
    for item, w in zip(gated, weights):
        item["prob"] = w / z
    gated.sort(key=lambda c: float(c["total_cost"]))
    return gated, compute_honest_text(gated), gate_used
