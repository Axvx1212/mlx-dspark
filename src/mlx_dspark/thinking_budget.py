"""End a reasoning block that has run on for too long.

A small reasoning model sometimes never stops thinking: one Ornith-1.5-9B request spent its whole
16,384-token allowance, 13 minutes on an M4, inside a single ``<think>`` block and returned neither
an answer nor a tool call. ``max_tokens`` can't help with that, since it ends the reply along with
the thinking. A thinking budget ends only the thinking: once the block has used ``budget`` tokens
the decode loop commits a closing sentence and the end marker as if the model had written them
(:func:`~mlx_dspark.generate._forced_round`), and the model goes on to its answer.

Checked between rounds, so a block can run over by up to one round's tokens. Everything the model
itself writes, before and after, is decoded as always.
"""

from __future__ import annotations

# The sentence Qwen publishes for thinking budgets, word for word: the models were trained around it
# and the wording steers what comes next. On Ornith-1.5-9B, the chance that the reply opens with a
# tool call the user had ruled out was 0.25-0.29 with it, 0.37-0.39 after a bare marker and 0.68
# after "... I will act now"; where a tool was needed it was the likeliest of five to call one.
CLOSING = ("\n\nConsidering the limited time by the user, I have to give the solution based on the "
           "thinking directly now.\n")


class ThinkingBudget:
    """One request's budget. The loops call :meth:`due` with their output before every round."""

    def __init__(self, budget: int, end_id: int, close_ids: list[int], *,
                 open_id: int | None = None, inside: bool = True):
        self.budget, self.end_id, self.open_id = int(budget), end_id, open_id
        self.close_ids = list(close_ids)
        self.inside = inside        # in a reasoning block right now
        self.spent = 0              # reasoning tokens so far
        self.capped = False         # the budget ended a block
        self._seen = 0

    def due(self, out_ids: list[int]) -> list[int]:
        """The tokens to commit now to close the block, or ``[]`` while there is budget left."""
        for t in out_ids[self._seen:]:
            if not self.inside:
                self.inside = t == self.open_id
            elif t == self.end_id:
                self.inside = False
            else:
                self.spent += 1
        self._seen = len(out_ids)
        if not self.inside or self.spent < self.budget:
            return []
        self.capped = True
        return list(self.close_ids)


def for_request(tokenizer, prompt_ids: list[int], budget: int | None) -> ThinkingBudget | None:
    """The budget for one request, or ``None`` when there is none or the model's reasoning isn't
    delimited by a single end-marker token (Inkling 2, muse): those run unlimited, as before."""
    if not budget or budget < 0:
        return None
    from .anthropic_api import prompt_opens_thinking

    def encode(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    try:
        closer = prompt_opens_thinking(tokenizer.decode(prompt_ids[-8:]))
        end = encode(closer or "</think>")
        opener = encode("<think>")
        close = encode(f"{CLOSING}{closer or '</think>'}\n\n")
    except Exception:  # noqa: BLE001 — a tokenizer this can't be done for decodes without a budget
        return None
    if len(end) != 1 or close.count(end[0]) != 1:
        return None
    if closer is None and len(opener) != 1:
        return None
    return ThinkingBudget(budget, end[0], close, inside=closer is not None,
                          open_id=opener[0] if len(opener) == 1 else None)


def combine(*budgets) -> int | None:
    """The smallest of the budgets that are set: a request can ask for less than the server allows,
    not for more."""
    return min((int(b) for b in budgets if b), default=None)


def requested(value) -> int | None:
    """A request's ``thinking_budget`` field; ``ValueError`` unless absent or a positive integer."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"'thinking_budget' must be a positive integer, got {value!r} "
                         "(to turn thinking off, send enable_thinking=false)")
    return value
