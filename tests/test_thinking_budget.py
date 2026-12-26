"""Thinking budgets: what gets committed, that the caches stay in step in every decode loop, and
how a request's budget and the server's combine."""

from __future__ import annotations

import pytest
import test_anthropic
import test_responses
import test_server
from test_dspark_tree import _tiny_dspark
from test_engine_requests import _engine
from test_tree import (
    PROMPT,
    _tiny_dense,
    _tiny_dflash2_for_dims,
    _tiny_hybrid,
    _tiny_hybrid_kernel,
    _Tok,
)

from mlx_dspark import thinking_budget as TB
from mlx_dspark.generate import dflash_generate, greedy_generate, speculative_generate
from mlx_dspark.lookup import lookup_generate
from mlx_dspark.target import Target

END, CLOSE = 60, [10, 11, 12, 60, 13]
BUDGET, N = 9, 40


def _think(budget=BUDGET, **kw):
    return TB.ThinkingBudget(budget, END, CLOSE, **kw)


# --------------------------------------------------------------------------- counting


def test_due_counts_only_reasoning_and_fires_once():
    t = _think(3)
    assert t.due([1]) == [] and t.due([1, 2]) == []
    assert t.due([1, 2, 3]) == CLOSE and t.capped
    assert t.due([1, 2, 3, *CLOSE, 7]) == [] and not t.inside
    assert t.due([1, 2, 3, *CLOSE, 7, *range(20, 50)]) == []        # the answer is free


def test_due_leaves_a_block_the_model_closed_itself():
    t = _think(5)
    assert t.due([1, 2, END, 4, 5, 6, 7, 8, 9]) == [] and not t.capped
    t = _think(3, inside=False, open_id=59)                         # the model opens its own block
    assert t.due([1, 2, 3, 4]) == []
    assert t.due([1, 2, 3, 4, 59, 5, 6]) == []
    assert t.due([1, 2, 3, 4, 59, 5, 6, 7]) == CLOSE


# --------------------------------------------------------------------------- the decode loops


def _generate(loop, target, hidden, think, **kw):
    kw = {"prompt_ids": PROMPT, "max_new_tokens": N, "think": think, **kw}
    if loop == "greedy":
        return greedy_generate(target, _Tok(), **kw)
    if loop == "greedy-sequential":                                 # the logprobs / penalties path
        return greedy_generate(target, _Tok(), logprobs=1, **kw)
    if loop == "lookup":
        return lookup_generate(target, _Tok(), **kw)
    if loop == "dspark":
        return speculative_generate(target, _Tok(), _tiny_dspark(hidden), max_draft_tokens=4, **kw)
    return dflash_generate(target, _Tok(), _tiny_dflash2_for_dims(target, hidden),
                           lookup_drafts=loop == "dflash+lookup", **kw)


def _think_unlike(ref, budget=BUDGET):
    """A budget whose end marker the (random, tiny) model does not happen to write itself."""
    end = next(i for i in range(62, 0, -1) if i not in ref and i not in CLOSE)
    return TB.ThinkingBudget(budget, end, [end if i == END else i for i in CLOSE])


def _closing_at(out, close=CLOSE):
    return next(i for i in range(len(out)) if out[i:i + len(close)] == close)


LOOPS = ["greedy", "greedy-sequential", "lookup", "dspark", "dflash", "dflash+lookup"]


@pytest.mark.parametrize("loop", LOOPS)
@pytest.mark.parametrize("make,hidden",
                         [(_tiny_dense, 32), (_tiny_hybrid, 32), (_tiny_hybrid_kernel, 64)])
def test_decoding_goes_on_as_if_the_model_had_written_the_closing(loop, make, hidden):
    """The reply is the model's own tokens, the closing text, then exactly what a fresh decode of
    prompt + all of that writes next: no cache is out of step after the forced tokens."""
    t = Target(make(), tokenizer=None)
    ref = greedy_generate(t, _Tok(), prompt_ids=PROMPT, max_new_tokens=N).token_ids
    think = _think_unlike(ref)
    res = _generate(loop, t, hidden, think)
    out, at = res.token_ids, _closing_at(res.token_ids, think.close_ids)
    assert think.capped and at >= BUDGET and out[:at] == ref[:at]
    assert at < BUDGET + (33 if "lookup" in loop or loop == "dspark" else 8)   # one round over
    after = at + len(CLOSE)
    assert len(out) == N == res.num_tokens and sum(res.accept_lengths) >= N - 1
    fresh = greedy_generate(t, _Tok(), prompt_ids=PROMPT + out[:after], max_new_tokens=N - after)
    assert out[after:] == fresh.token_ids
    assert getattr(t, "_pending", None) is None


@pytest.mark.parametrize("loop", LOOPS)
def test_max_tokens_still_ends_the_reply_inside_the_closing(loop):
    t = Target(_tiny_dense(), tokenizer=None)
    seen = []
    res = _generate(loop, t, 32, _think(), max_new_tokens=BUDGET + 2,
                    on_round=lambda **r: seen.append(r["committed"]))
    assert len(res.token_ids) == BUDGET + 2 and res.finish_reason == "length"


@pytest.mark.parametrize("loop", ["greedy", "lookup", "dspark", "dflash"])
def test_sampling_and_an_unused_budget(loop):
    t = Target(_tiny_dense(), tokenizer=None)
    out = _generate(loop, t, 32, _think(2), temperature=0.8, seed=2).token_ids
    assert 2 <= _closing_at(out) < 36 and len(out) == N
    plain = _generate(loop, t, 32, None).token_ids
    assert _generate(loop, t, 32, _think(1000)).token_ids == plain      # not reached: no effect


# --------------------------------------------------------------------------- per request


class _ThinkTok(_Tok):
    """One id per marker, like the real tokenizers; anything else is one id per word."""

    MARKS = {"<think>": 59, "</think>": END}
    opened = True

    def encode(self, text, add_special_tokens=False):
        for mark in self.MARKS:
            text = text.replace(mark, f" {mark} ")
        return [self.MARKS.get(w, 1 + len(w) % 50) for w in text.split()]

    def decode(self, ids, **kw):
        return "<think>\n" if self.opened else "hello"


def test_for_request_needs_a_budget_and_a_single_token_end_marker():
    tok = _ThinkTok()
    t = TB.for_request(tok, PROMPT, 100)
    assert (t.budget, t.end_id, t.open_id, t.inside) == (100, END, 59, True)
    assert t.close_ids.count(END) == 1 and len(t.close_ids) > 5
    assert TB.for_request(tok, PROMPT, None) is None and TB.for_request(tok, PROMPT, 0) is None
    tok.opened = False
    assert TB.for_request(tok, PROMPT, 100).inside is False
    tok.MARKS = {}                                                  # `</think>` is ordinary text
    tok.encode = lambda text, **kw: [1, 2, 3]
    assert TB.for_request(tok, PROMPT, 100) is None


def test_the_smaller_budget_wins():
    assert TB.combine(None, None) is None and TB.combine(0, None) is None
    assert TB.combine(4096, None) == 4096 and TB.combine(None, 100) == 100
    assert TB.combine(4096, 31999) == 4096 and TB.combine(4096, 100) == 100


@pytest.mark.parametrize("mode", ["baseline", "dspark"])
def test_engine_applies_the_server_budget_and_keeps_the_prefix_cache_right(mode, capfd):
    def ask(engine, ids, **kw):
        engine.tokenizer = tok
        return engine.generate(ids, max_tokens=N, temperature=0.0, stop=None, seed=None, **kw)

    tok, long = _ThinkTok(), [(5 * i + 3) % 59 for i in range(40)]
    engine, fresh = _engine(mode, thinking_budget=BUDGET), _engine(mode, prefix_cache=False)
    unused = _think_unlike(ask(fresh, long).token_ids).end_id
    tok.MARKS = {"<think>": 63, "</think>": unused}
    first = ask(engine, long)
    assert first.thinking_capped and unused in first.token_ids
    assert engine.spec_info(first)["thinking_capped"] is True
    assert "thinking budget used up" in capfd.readouterr().err
    assert not ask(fresh, long).thinking_capped
    assert ask(fresh, long, thinking_budget=5).thinking_capped      # a request alone can set one
    follow_up = long + first.token_ids + PROMPT                     # turn 2 reuses turn 1's cache
    second = ask(engine, follow_up)
    assert second.reused_tokens >= len(long)
    assert second.token_ids == ask(fresh, follow_up, thinking_budget=BUDGET).token_ids


# --------------------------------------------------------------------------- the three APIs


class _Recording:
    """A fake engine that takes the argument; the plain fakes don't, so every other server test
    also proves that a request without a budget is passed on as before."""

    def generate(self, prompt_ids, *, thinking_budget=None, **kw):
        res = super().generate(prompt_ids, **kw)
        self.calls[-1]["thinking_budget"] = thinking_budget
        return res


CHAT = {"messages": [{"role": "user", "content": "hi"}]}


@pytest.mark.parametrize("module,path,body,want", [
    (test_server, "/v1/chat/completions", {**CHAT, "thinking_budget": 50}, 50),
    (test_server, "/v1/chat/completions", CHAT, None),
    (test_responses, "/v1/responses", {"input": "hi", "thinking_budget": 50}, 50),
    (test_anthropic, "/v1/messages",
     {**CHAT, "max_tokens": 90, "thinking": {"type": "enabled", "budget_tokens": 50}}, 50),
    (test_anthropic, "/v1/messages", {**CHAT, "max_tokens": 90, "thinking": {"type": "adaptive"}}, None),
    (test_anthropic, "/v1/messages",
     {**CHAT, "max_tokens": 90, "thinking": {"type": "enabled", "budget_tokens": "lots"}}, None),
])
def test_request_budget_reaches_the_engine(module, path, body, want):
    engine = type("E", (_Recording, module._FakeEngine), {})()
    httpd, base = _serve(engine)
    try:
        assert _post(base + path, body)[0] == 200
        assert engine.calls[-1]["thinking_budget"] == want
    finally:
        httpd.shutdown()


@pytest.mark.parametrize("bad", [0, -5, "many", 1.5, True])
@pytest.mark.parametrize("path,body", [("/v1/chat/completions", CHAT), ("/v1/responses", {"input": "hi"})])
def test_bad_budget_is_a_clear_400(path, body, bad):
    engine = type("E", (_Recording, test_responses._FakeEngine), {})()
    httpd, base = _serve(engine)
    try:
        status, text = _post(base + path, {**body, "thinking_budget": bad})
        assert status == 400 and "thinking_budget" in text and not engine.calls
    finally:
        httpd.shutdown()


def _serve(engine):
    import threading
    from http.server import ThreadingHTTPServer

    from mlx_dspark import server as S

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(engine, api_key=None))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _post(url, obj):
    import json
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
