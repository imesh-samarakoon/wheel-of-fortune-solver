"""The beam search's and the scorer's batched reads, checked against brute force. No real model.

``beam_search`` and ``score_many`` read their numbers off the device in bulk (one gather and top-k
for the whole frontier, one read per batch of answers) instead of a few reads per row or per
token. That must change nothing but speed, so here a tiny stand-in "model" whose next-token
distribution depends only on the last token (a Markov chain over a ten-token vocabulary) is run
through the real search code, and every number it produces is compared with the chain's own
arithmetic.

Needs PyTorch (the search code does) but no weights and no network.
"""

import math

import pytest

torch = pytest.importorskip("torch")

from wof import timing  # noqa: E402
from wof.board import Board  # noqa: E402
from wof.search import LLMSolver, token_fits  # noqa: E402

TOKENS = [" ", "A", "B", "C", "AB", "BC", "ABC", " A", " B", "\n"]  # ids 0..9; "\n" ends an answer
END = 9
V = len(TOKENS)


class FakeCache:
    """A KV cache with nothing in it: the chain's next-token log-probs never look back."""

    def get_seq_length(self):
        return 0

    def reorder_cache(self, idx):
        pass

    def batch_repeat_interleave(self, n):
        pass


class FakeModel:
    """next-token logits = a fixed table row picked by each row's last token."""

    def __init__(self, table):
        self.table = table

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=None, past_key_values=None):
        return type("Out", (), {"logits": self.table[input_ids], "past_key_values": past_key_values})()

    __call__ = forward


@pytest.fixture
def chain():
    torch.manual_seed(0)
    table = torch.randn(V, V) * 2
    logp = torch.log_softmax(table, dim=-1)  # logp[a][b] = log P(next token b | last token a)
    s = LLMSolver.__new__(LLMSolver)
    s.torch, s.device, s.share_prompt = torch, "cpu", False
    s.model, s.token_text = FakeModel(table), {i: t for i, t in enumerate(TOKENS) if t != "\n"}
    s.end_ids = torch.tensor([END])
    s.tok = type("Tok", (), {"decode": staticmethod(lambda ids: TOKENS[ids[0]])})()
    s._encode = lambda text: torch.tensor([[TOKENS.index(t) for t in _split(text)]])
    s._start = lambda prompt, shared=None: (logp[0][None].clone(), FakeCache())  # the prompt "ends" in token 0

    def legal_ids(board, case=None):
        template, allowed = " " + board.template, frozenset("ABC")
        return [torch.tensor([i for i, t in s.token_text.items() if token_fits(template, allowed, pos, t)],
                             dtype=torch.long) for pos in range(len(template))]

    s.legal_ids = legal_ids
    return s, logp


def _split(text):
    """The one way these tests write ``text`` as tokens: longest token first, greedy."""
    out, i = [], 0
    while i < len(text):
        t = max((t for t in TOKENS if t != "\n" and text.startswith(t, i)), key=len)
        out.append(t)
        i += len(t)
    return out


def _chain_score(logp, ids):
    """log P(tokens) and log P(stop) by hand: the model sees token 0 last, then each of ``ids``."""
    prev, total = 0, 0.0
    for t in ids:
        total += float(logp[prev][t])
        prev = t
    return total, float(logp[prev][END])


def _every_answer(board, logp):
    """Every way to write the board as tokens, depth first: {token ids: (log P, log P(stop))}."""
    template, found = " " + board.template, {}

    def grow(pos, ids):
        if pos == len(template):
            found[tuple(ids)] = _chain_score(logp, ids)
            return
        for i, t in enumerate(TOKENS[:-1]):
            if token_fits(template, frozenset("ABC"), pos, t):
                grow(pos + len(t), ids + [i])

    grow(0, [])
    return found


def test_beam_search_finds_every_answer_with_the_chains_own_probabilities(chain):
    solver, logp = chain
    board = Board.from_answer("ABC AB")  # all hidden, a space between: many ways to tokenize
    res = solver.beam_search("prompt", board, beams=10_000, keep=10_000)
    want = _every_answer(board, logp)
    assert len(res.paths) == len(want) > 20
    for p in res.paths:
        ids = tuple(TOKENS.index(s.text) for s in p.steps)
        total, stop = want[ids]
        assert math.isclose(sum(s.logprob for s in p.steps), total, abs_tol=1e-5)
        assert math.isclose(p.end_logprob, stop, abs_tol=1e-5)
        assert all(s.fit_logmass <= 1e-6 for s in p.steps)  # a log of a probability
    assert [p.logprob for p in res.paths] == sorted((p.logprob for p in res.paths), reverse=True)


def test_a_narrow_beam_keeps_the_best_answers_of_the_wide_one(chain):
    solver, logp = chain
    board = Board.from_answer("ABC AB")
    wide = solver.beam_search("prompt", board, beams=10_000, keep=10_000)
    narrow = solver.beam_search("prompt", board, beams=3, keep=3)
    assert len(narrow.paths) == 3
    # the single best answer is the best at every position, so even 3 beams cannot lose it
    assert narrow.paths[0].text == wide.paths[0].text


@pytest.mark.parametrize("fit_mass", [False, True])
@pytest.mark.parametrize("prefixed", [False, True])
def test_score_many_matches_the_chain_with_or_without_fit_mass_and_a_shared_prefix(chain, fit_mass, prefixed):
    solver, logp = chain
    board = Board.from_answer("ABC AB")
    texts = ["ABC AB", "ABC BC", "AB  BC", "AB  AB"]  # each fits the board; the first two start with " ABC"
    prefixes = None
    if prefixed:  # only answers that really start with the prefix may share it
        texts = texts[:2]
        prefixes = [" ABC"] * len(texts)
    got = solver.score_many("prompt", board, texts, batch=2, prefixes=prefixes, fit_mass=fit_mass)
    assert [p.text for p in got] == texts
    for p, t in zip(got, texts):
        ids = [TOKENS.index(x) for x in _split(" " + t)]
        total, stop = _chain_score(logp, ids)
        assert [s.text for s in p.steps] == _split(" " + t)
        assert math.isclose(sum(s.logprob for s in p.steps), total, abs_tol=1e-4)
        assert math.isclose(p.end_logprob, stop, abs_tol=1e-4)
        assert all(math.isnan(s.fit_logmass) for s in p.steps) == (not fit_mass)


def test_score_asks_for_the_fit_mass_and_score_many_does_not_by_default(chain):
    solver, _ = chain
    board = Board.from_answer("ABC AB")
    assert all(math.isfinite(s.fit_logmass) for s in solver.score("prompt", board, "ABC AB").steps)
    assert all(math.isnan(s.fit_logmass) for s in solver.score_many("prompt", board, ["ABC AB"])[0].steps)


# --- timing a GPU honestly ---------------------------------------------------------------------

class FakeTorch:
    """Records which device ``synchronize`` was asked of."""

    def __init__(self):
        self.synced = []
        self.cuda = type("C", (), {"synchronize": staticmethod(lambda: self.synced.append("cuda"))})()
        self.mps = type("M", (), {"synchronize": staticmethod(lambda: self.synced.append("mps"))})()


@pytest.mark.parametrize("device, expect", [("cuda", ["cuda"]), ("cuda:1", ["cuda"]), ("mps", ["mps"]), ("cpu", [])])
def test_timing_waits_for_the_gpu_so_a_span_owns_its_own_time(device, expect):
    s = LLMSolver.__new__(LLMSolver)
    s.torch, s.device = FakeTorch(), device
    timing.enable()
    try:
        s._sync()
    finally:
        timing.disable()
    assert s.torch.synced == expect


def test_without_timing_nothing_waits_so_the_cpu_and_gpu_keep_overlapping():
    s = LLMSolver.__new__(LLMSolver)
    s.torch, s.device = FakeTorch(), "mps"
    timing.disable()
    s._sync()
    assert s.torch.synced == []
