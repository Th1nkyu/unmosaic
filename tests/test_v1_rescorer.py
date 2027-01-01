"""Unit tests for hard-gated pluggable rescorer, 0-LM auto mode, and OpenAI-compatible HTTP fallback."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import socket
import threading

import pytest

from unmosaic.rescorer import (
    LocalNGramRescorer,
    NullRescorer,
    OpenAICompatibleRescorer,
    build_rescorer,
    compute_honest_text,
    rescore_with_physical_gate,
)


def _start_mock_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[HTTPServer, str]:
    server = HTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, f"http://127.0.0.1:{port}"


def _unused_port_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def test_build_rescorer_auto_null_on_hex_and_zero_weight():
    assert isinstance(build_rescorer(charset="0123456789abcdef"), NullRescorer)
    assert isinstance(build_rescorer(charset="0123456789"), NullRescorer)
    assert isinstance(build_rescorer(lm_weight=0.0, charset="明天去公园"), NullRescorer)
    assert isinstance(build_rescorer(lm_weight=0.2), LocalNGramRescorer)


def test_local_ngram_mixed_scoring():
    r = LocalNGramRescorer()
    assert r.score_text("明天去公园", lang="zh") > r.score_text("㬼齾爩麤龗", lang="zh")
    assert r.score_text("the quick", lang="en") > r.score_text("qxj kzvpq", lang="en")
    # Mixed CJK + digit should not suffer a harsh -9.0 unigram penalty on the digit
    mixed = r.score_text("明天3点", lang="auto")
    bad = r.score_text("明㬼3龗", lang="auto")
    assert mixed > bad + 10.0

    # Unified Zipfian word-NLL ranks fluent EN above thin-stem / 1-char spam
    assert r.score_text("this is a test example", lang="en") > r.score_text("i sir i or re er so to re", lang="en")
    assert r.score_text("this is a test example", lang="en") > r.score_text("a a a a a", lang="en")
    assert r.score_text("hello world", lang="en") > r.score_text("xqzjk wprld", lang="en") + 10.0


def test_en_word_order_breaks_close_mosaic_ties():
    from unmosaic.lm import en_word_nll

    scorer = LocalNGramRescorer()
    # A permutation keeps every unigram cost identical.
    for good, bad in (("it is a test", "it a is test"), ("this is the time", "this the is time"),
                      ("text it is a example words", "test it i cos always sounds")):
        assert en_word_nll(good) < en_word_nll(bad)
        assert scorer.score_text(good, lang="auto") > scorer.score_text(bad, lang="auto")


def test_hard_physical_gate_blocks_fluent_hallucination_sse_and_nll():
    rescorer = LocalNGramRescorer()
    # SSE mode: fluent "明天去公园" has bad alpha_rmse=0.12 (gate is max(0.02, 0.08*0.01) = 0.02 -> cutoff 0.03)
    cands_sse = [
        {"text": "甲乙丙丁戊", "phys_cost": 20 * (0.01 ** 2), "alpha_rmse": 0.01},
        {"text": "明天去公园", "phys_cost": 20 * (0.12 ** 2), "alpha_rmse": 0.12},
    ]
    ranked, honest, gate = rescore_with_physical_gate(
        cands_sse, model="exact", n_active_blocks=20, lm_weight=5.0, rescorer=rescorer, lang="zh"
    )
    assert abs(gate - 0.02) < 1e-6
    assert [c["text"] for c in ranked] == ["甲乙丙丁戊"]
    assert honest == "甲乙丙丁戊"

    # NLL mode: gate = clamp(0.35 * 10, 2.0, 12.0) = 3.5 nats
    cands_nll = [
        {"text": "甲乙丙丁戊", "phys_cost": 10.0},
        {"text": "明天去公园", "phys_cost": 15.0},
    ]
    ranked_nll, _, gate_nll = rescore_with_physical_gate(
        cands_nll, model="continuous_psf", n_active_blocks=10, lm_weight=5.0, rescorer=rescorer, lang="zh"
    )
    assert abs(gate_nll - 3.5) < 1e-6
    assert [c["text"] for c in ranked_nll] == ["甲乙丙丁戊"]


def test_compute_honest_text_masks_split_positions():
    ranked = [
        {"text": "明天", "prob": 0.55},
        {"text": "明大", "prob": 0.45},
    ]
    assert compute_honest_text(ranked) == "明□"


def test_openai_compatible_completions_happy_path():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            assert self.path == "/v1/completions"
            prompt = body["prompt"]
            lps = [-0.2, -0.3] if prompt == "明天" else [-5.0, -6.0]
            resp = json.dumps({"choices": [{"logprobs": {"token_logprobs": [None] + lps}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, *args) -> None:
            return

    server, url = _start_mock_server(Handler)
    try:
        r = OpenAICompatibleRescorer(url, "test-lm", timeout=3.0)
        scores = r.score_candidates(["明天", "甲乙"], lang="zh")
        assert abs(scores[0] - (-0.5)) < 1e-6
        assert abs(scores[1] - (-11.0)) < 1e-6
    finally:
        server.shutdown()
        server.server_close()


def test_openai_compatible_chat_fallback_on_404():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if self.path == "/v1/completions":
                self.send_response(404)
                self.end_headers()
                return
            assert self.path == "/v1/chat/completions"
            resp = json.dumps({"choices": [{"message": {"content": "[-1.5, -12.0]"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, *args) -> None:
            return

    server, url = _start_mock_server(Handler)
    try:
        r = OpenAICompatibleRescorer(url, "chat-lm", timeout=3.0)
        scores = r.score_candidates(["明天", "甲乙"], lang="zh")
        assert scores == [-1.5, -12.0]
    finally:
        server.shutdown()
        server.server_close()


def test_openai_compatible_500_and_unreachable_fallback_gracefully():
    class Handler500(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(500)
            self.end_headers()

        def log_message(self, *args) -> None:
            return

    server, url = _start_mock_server(Handler500)
    try:
        notes: list[str] = []
        r = OpenAICompatibleRescorer(url, "broken-lm", timeout=2.0)
        cands = [{"text": "明天", "phys_cost": 1.0}, {"text": "㬼齾", "phys_cost": 1.2}]
        ranked, _, _ = rescore_with_physical_gate(
            cands, model="continuous_psf", n_active_blocks=10, lm_weight=0.5, rescorer=r, lang="zh", notes=notes
        )
        assert ranked[0]["text"] == "明天"
        assert any("rescorer_fallback=local_ngram" in n for n in notes)
    finally:
        server.shutdown()
        server.server_close()

    notes2: list[str] = []
    r_dead = OpenAICompatibleRescorer(_unused_port_url(), "dead-lm", timeout=1.0)
    ranked2, _, _ = rescore_with_physical_gate(
        [{"text": "明天", "phys_cost": 1.0}, {"text": "㬼齾", "phys_cost": 1.2}],
        model="continuous_psf", n_active_blocks=10, lm_weight=0.5, rescorer=r_dead, lang="zh", notes=notes2,
    )
    assert ranked2[0]["text"] == "明天"
    assert any("rescorer_fallback=local_ngram" in n for n in notes2)
