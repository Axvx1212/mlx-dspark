"""Draft from the part of the vocabulary the text is using.

A DFlash 1 drafter ranks its candidates with the target's whole output head. On a
memory-bandwidth-bound GPU that read is a fixed cost per round: 7.4 ms of an 84 ms round on
Ornith-1.5-9B and an M4, for 248,320 rows, of which English and code use the first 95,000. BPE
vocabularies learned on Latin text and code first keep those merges at the front, in id order, so
the rows worth scoring are two plain slices of the head, read in place (no copy, no extra memory):

  * the **core**: the leading ids, up to where other scripts take over;
  * the **tail**: the added tokens (chat, tool and thinking markers).

Only proposals change, never output: the target still verifies every token over its whole head, and
a sampled round is exact for any proposal distribution its tokens were really drawn from. What a
missing row costs is acceptance, one round each time the text needs it. So the drafter goes back to
the whole head while the recent text keeps leaving the core (:class:`Recent`), which is where
Chinese or Russian text stays, at the cost it always had.

The idea is oMLX's (``omlx/speculative/dflash/vocabulary.py``, Apache-2.0), which also builds
per-script groups of scattered rows; this is an independent and much smaller implementation.
``MLX_DSPARK_DRAFT_VOCAB=0`` turns it off.
"""

from __future__ import annotations

import os
from collections import deque

import mlx.core as mx
import mlx.nn as nn

ENABLED = os.environ.get("MLX_DSPARK_DRAFT_VOCAB", "1").strip().lower() not in (
    "0", "false", "off", "no")

_BLOCK, _FINE = 1024, 64        # ids per step when looking for the end of the core, then refining
_FOREIGN_SHARE = 0.25           # a block with this share of other-script tokens is past the core
_MIN_CORE = 8192                # a shorter core means scripts are mixed from the start: no gain
_MAX_SHARE = 0.7                # of the head; above it the saving isn't worth the misses
# Back to the whole head when this many of the last tokens lie outside the core. One such token
# costs about as much as reading the whole head for 48 tokens, so a lone emoji changes nothing and
# a sentence in another script switches within a round or two.
_WINDOW, _OUTSIDE = 48, 2


def _foreign(text: str) -> bool:
    """Whether a token carries a letter of another script than Latin. Digits, punctuation, spaces,
    symbols and pieces of a character count as neutral."""
    return any(ch.isalpha() and not (ord(ch) < 0x250 or 0x1E00 <= ord(ch) < 0x1F00)
               for ch in text)


def plan(texts: list[str], first_added: int) -> tuple[int, int] | None:
    """``(core end, tail start)`` for a vocabulary given every id's text, or ``None`` when its ids
    are not laid out so that scoring those two slices would pay."""
    def share(a, b):
        return sum(map(_foreign, texts[a:b])) / max(1, b - a)

    end = 0
    while end + _BLOCK <= first_added and share(end, end + _BLOCK) < _FOREIGN_SHARE:
        end += _BLOCK
    while end + _FINE <= first_added and share(end, end + _FINE) < _FOREIGN_SHARE:
        end += _FINE
    tail = first_added // _FINE * _FINE
    if end < _MIN_CORE or end >= tail:
        return None
    return end, tail


class DraftVocab:
    """The two head slices of one bound drafter, and the maps between their rows and token ids."""

    def __init__(self, head: nn.QuantizedLinear, core_end: int, tail_start: int, vocab: int):
        self.head = head
        self.core_end, self.tail_start, self.vocab = core_end, tail_start, vocab
        self.rows = core_end + vocab - tail_start
        self._parts = [tuple(head[name][a:b] for name in ("weight", "scales", "biases"))
                       for a, b in ((0, core_end), (tail_start, vocab))]
        mx.eval(self._parts)                        # views of the head's own buffers

    def logits(self, hidden: mx.array) -> mx.array:
        """Head logits of the kept rows, ``[..., rows]``: core first, then the tail."""
        return mx.concatenate([
            mx.quantized_matmul(hidden, w, scales=s, biases=b, transpose=True,
                                group_size=self.head.group_size, bits=self.head.bits)
            for w, s, b in self._parts], axis=-1)

    def ids(self, rows: mx.array) -> mx.array:
        """Token ids of row indices into :meth:`logits`."""
        return mx.where(rows < self.core_end, rows, rows + (self.tail_start - self.core_end))

    def widen(self, probs: mx.array) -> mx.array:
        """Probabilities over the kept rows as probabilities over the vocabulary."""
        gap = mx.zeros((*probs.shape[:-1], self.tail_start - self.core_end), dtype=probs.dtype)
        return mx.concatenate(
            [probs[..., :self.core_end], gap, probs[..., self.core_end:]], axis=-1)

    def outside(self, token: int) -> bool:
        return self.core_end <= token < self.tail_start


def _build(drafter, tokenizer) -> DraftVocab | None:
    head = drafter.lm_head
    if (not isinstance(head, nn.QuantizedLinear) or getattr(head, "mode", "affine") != "affine"
            or head.get("biases") is None or "bias" in head):
        return None
    backend = getattr(getattr(tokenizer, "_tokenizer", tokenizer), "backend_tokenizer", None)
    if backend is None:
        return None
    added = backend.get_added_tokens_decoder()
    vocab = min(int(drafter.vocab_out), int(head["weight"].shape[0]))
    first_added = min((i for i in added), default=vocab)
    texts = [backend.decode([i], skip_special_tokens=False) for i in range(min(first_added, vocab))]
    slices = plan(texts, len(texts))
    if slices is None:
        return None
    dv = DraftVocab(head, *slices, vocab)
    return dv if dv.rows <= _MAX_SHARE * vocab else None


def for_drafter(drafter, tokenizer) -> DraftVocab | None:
    """The :class:`DraftVocab` of a bound drafter (built once, ~0.1 s, and kept on it), or
    ``None``: turned off, a drafter that picks its candidates another way (DFlash 2, DSpine), or a
    head or vocabulary it can't be done for."""
    if not ENABLED or getattr(drafter, "selects_paths", False):
        return None
    cached = getattr(drafter, "_draft_vocab", None)
    if cached is None or cached[0] is not drafter.lm_head:
        try:
            dv = _build(drafter, tokenizer)
        except Exception:  # noqa: BLE001 — an optional speed-up must never break a request
            dv = None
        cached = (drafter.lm_head, dv)
        object.__setattr__(drafter, "_draft_vocab", cached)   # past nn.Module: not a parameter
    return cached[1]


class Recent:
    """Follows a generation and says, round by round, which rows its next block should score."""

    def __init__(self, vocab: DraftVocab, prompt_ids: list[int]):
        self.vocab = vocab
        self._last = deque((vocab.outside(t) for t in prompt_ids[-_WINDOW:]), maxlen=_WINDOW)
        self._seen = 0

    def pick(self, out_ids: list[int]) -> DraftVocab | None:
        """The narrow vocabulary, or ``None`` for the whole head."""
        self._last.extend(self.vocab.outside(t) for t in out_ids[self._seen:])
        self._seen = len(out_ids)
        return self.vocab if sum(self._last) < _OUTSIDE else None
