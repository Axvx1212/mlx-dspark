"""Drafting from part of the vocabulary (draft_vocab.py)."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlx_dspark import draft_vocab as D
from mlx_dspark.generate import _spec_sample_accept_arr

V, H = 16384, 64
CORE, ADDED = 9216, 16000          # ids: Latin | Chinese | added tokens (then padding rows)


class _Backend:
    def __init__(self, texts, added):
        self.texts, self.added = texts, added

    def decode(self, ids, skip_special_tokens=False):
        return self.texts[ids[0]]

    def get_added_tokens_decoder(self):
        return dict.fromkeys(self.added)


def _texts():
    latin = ["the", " fn", "é", "→", "42", "\ufffd", "ạ", ")\n"]
    return [latin[i % 8] if i < CORE else "中文字符"[i % 4] for i in range(ADDED)]


def _pair(texts=None, added=range(ADDED, ADDED + 20), head=None):
    mx.random.seed(0)
    if head is None:
        head = nn.QuantizedLinear.from_linear(nn.Linear(H, V, bias=False), group_size=64, bits=4)
    drafter = nn.Module()
    drafter.lm_head, drafter.vocab_out, drafter.selects_paths = head, V, False
    return drafter, SimpleNamespace(backend_tokenizer=_Backend(texts or _texts(), added))


def test_plan_finds_where_other_scripts_take_over():
    assert D.plan(_texts(), ADDED) == (CORE, ADDED)
    sprinkled = _texts()
    for i in range(0, CORE, 9):                    # a few other-script tokens stay in the core
        sprinkled[i] = "я"
    assert D.plan(sprinkled, ADDED) == (CORE, ADDED)
    mixed = ["the" if i % 2 else "中" for i in range(ADDED)]
    assert D.plan(mixed, ADDED) is None            # scripts mixed from the first id
    assert D.plan(["the"] * ADDED, ADDED) is None  # nothing to leave out


def test_rows_ids_and_probabilities_line_up_with_the_whole_head():
    drafter, tok = _pair()
    dv = D.for_drafter(drafter, tok)
    assert (dv.core_end, dv.tail_start, dv.rows) == (CORE, ADDED, CORE + V - ADDED)
    h = mx.random.normal((1, 7, H))
    full, narrow = drafter.lm_head(h), dv.logits(h)
    kept = mx.concatenate([mx.arange(CORE), mx.arange(ADDED, V)])
    assert mx.allclose(narrow, full[..., kept], atol=1e-5).item()
    assert mx.array_equal(dv.ids(mx.arange(dv.rows)), kept).item()
    q = mx.softmax(narrow[0], axis=-1)
    wide = dv.widen(q)
    assert wide.shape == (7, V) and mx.array_equal(wide[:, kept], q).item()
    assert wide[:, CORE:ADDED].sum().item() == 0


def test_built_once_and_leaves_no_parameters_on_the_drafter():
    drafter, tok = _pair()
    before = len(tree_flatten(drafter.parameters()))
    dv = D.for_drafter(drafter, tok)
    assert D.for_drafter(drafter, None) is dv
    assert len(tree_flatten(drafter.parameters())) == before
    drafter.lm_head = nn.QuantizedLinear.from_linear(nn.Linear(H, V, bias=False), 64, 4)
    assert D.for_drafter(drafter, tok) is not dv   # bound to another target


def test_declines_what_it_cannot_serve(monkeypatch):
    assert D.for_drafter(*_pair(head=nn.Linear(H, V, bias=False))) is None
    assert D.for_drafter(_pair()[0], SimpleNamespace()) is None
    drafter, tok = _pair()
    drafter.selects_paths = True                   # DFlash 2 / DSpine rank candidates themselves
    assert D.for_drafter(drafter, tok) is None
    monkeypatch.setattr(D, "ENABLED", False)
    assert D.for_drafter(*_pair()) is None


def test_whole_head_while_the_text_is_in_another_script():
    dv = D.for_drafter(*_pair())
    latin, chinese, marker = 5, CORE + 5, ADDED + 1
    r = D.Recent(dv, [latin] * 100 + [marker] * 3)
    out = [latin] * 4
    assert r.pick(out) is dv
    out += [chinese]
    assert r.pick(out) is dv                       # one stray token (an emoji) changes nothing
    out += [chinese]
    assert r.pick(out) is None
    out += [latin] * 48
    assert r.pick(out) is dv                       # and back once the text is Latin again
    assert D.Recent(dv, [chinese] * 20).pick([]) is None      # the prompt counts


@pytest.mark.parametrize("missing", [0.0, 0.3])
def test_sampled_round_stays_exact_when_the_draft_cannot_propose_a_token(missing):
    """``missing`` = the target's probability on tokens the narrow draft never proposes."""
    p = np.array([0.4, 0.2, 0.1, 0.0, 0.0, 0.0])
    p[3:5] = missing / 2
    p[:3] *= (1 - missing) / p[:3].sum()
    q = np.array([0.2, 0.5, 0.3, 0.0, 0.0, 0.0])
    logits = mx.log(mx.array(np.stack([p, p]), dtype=mx.float32) + 1e-30)
    mx.random.seed(3)
    n_draws, tokens = 6000, []
    drafts = mx.random.categorical(mx.log(mx.array(q) + 1e-30), num_samples=n_draws)
    for i in range(n_draws):
        d = drafts[i:i + 1]
        n, repl = _spec_sample_accept_arr(logits, d, mx.array(q[None]), 1.0)
        tokens.append(mx.where(n > 0, d[0].astype(mx.uint32), repl.astype(mx.uint32)))
        if i % 500 == 499:
            mx.eval(tokens)
    freq = np.bincount(np.array(mx.stack(tokens)), minlength=6) / n_draws
    assert np.abs(freq - p).max() < 0.02
