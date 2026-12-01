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
    s.torch, s.device, s.share_prompt, s.lazy_beams = torch, "cpu", False, False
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


# --- the frontier-only search, against a model that remembers the whole answer ----------------------
#
# The Markov stand-in above only looks at the last token, so it cannot tell whether each row was given
# its own history. This one's next-token distribution depends on (the sum of every token so far) mod 7
# and the last token, and it reads that sum back out of the KV cache the search hands it, through the
# attention mask. A parent cache stacked in the wrong order, padded wrongly or masked wrongly changes
# a distribution, and the brute force below disagrees.

N_PROMPT, MOD = 5, 7


class HistoryModel:
    def __init__(self, table):
        self.table = table  # [MOD * V, V]

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=None, past_key_values=None):
        cache = past_key_values
        rows = input_ids.shape[0]
        first = cache.layers[0]
        seen = first.keys.shape[-2]  # answer tokens in the cache so far (padding included)
        ids = first.keys[:, 0, :, 0] if seen else torch.zeros(rows, 0)  # the token ids each row wrote there
        visible = attention_mask[:, N_PROMPT:N_PROMPT + seen].to(ids.dtype)
        history = (ids * visible).sum(1).long()
        last = input_ids[:, 0]
        assert torch.equal(position_ids[:, 0], N_PROMPT + visible.sum(1).long()), "a row got another row's position"
        assert attention_mask.shape[1] == N_PROMPT + seen + 1
        for layer in cache.layers:  # this token's keys and values: its id, in every slot
            kv = last.float()[:, None, None, None].expand(rows, 2, 1, 3).contiguous()
            layer.update(kv, kv)
        return type("Out", (), {"logits": self.table[(history + last) % MOD * V + last][:, None],
                                "past_key_values": cache})()

    __call__ = forward


@pytest.fixture
def memory():
    pytest.importorskip("transformers")
    from transformers import DynamicCache

    torch.manual_seed(1)
    table = torch.randn(MOD * V, V) * 2
    logp = torch.log_softmax(table, dim=-1)
    s = LLMSolver.__new__(LLMSolver)
    s.torch, s.device, s.share_prompt, s.lazy_beams = torch, "cpu", True, True
    s.model, s.token_text = HistoryModel(table), {i: t for i, t in enumerate(TOKENS) if t != "\n"}
    s.end_ids = torch.tensor([END])

    def start(prompt, shared=None):
        cache = DynamicCache()
        for i in range(2):  # a "prompt" of N_PROMPT tokens in a two-layer model
            cache.update(torch.zeros(1, 2, N_PROMPT, 3), torch.zeros(1, 2, N_PROMPT, 3), i)
        return logp[0][None].clone(), cache

    s._start = start

    def legal_ids(board, case=None):
        template, allowed = " " + board.template, frozenset("ABC")
        return [torch.tensor([i for i, t in s.token_text.items() if token_fits(template, allowed, pos, t)],
                             dtype=torch.long) for pos in range(len(template))]

    s.legal_ids = legal_ids
    return s, logp


def _brute(solver, board):
    """Every tokenization of the board -> its log P and log P(stop), by walking the same model by hand."""
    table = solver.model.table
    logp = torch.log_softmax(table, dim=-1)
    template, found = " " + board.template, {}

    def grow(pos, ids, history, last, total):
        if pos == len(template):
            found[tuple(ids)] = (total, float(logp[(history + last) % MOD * V + last][END]))
            return
        for i, t in enumerate(TOKENS[:-1]):
            if token_fits(template, frozenset("ABC"), pos, t):
                # the model is shown ``last`` with ``history`` = the ids before it
                grow(pos + len(t), ids + [i], history + last, i,
                     total + float(logp[(history + last) % MOD * V + last][i]))

    grow(0, [], 0, 0, 0.0)
    return found


def _compare_to_brute(res, want):
    assert len(res.paths) == len(want) > 20
    for p in res.paths:
        total, stop = want[tuple(TOKENS.index(s.text) for s in p.steps)]
        assert math.isclose(sum(s.logprob for s in p.steps), total, abs_tol=1e-5)
        assert math.isclose(p.end_logprob, stop, abs_tol=1e-5)


@pytest.mark.parametrize("lazy", [False, True])
def test_both_searches_give_every_answer_the_probability_its_own_history_implies(memory, lazy):
    solver, _ = memory
    solver.lazy_beams = lazy
    board = Board.from_answer("ABC AB")
    _compare_to_brute(solver.beam_search("p", board, beams=10_000, keep=10_000), _brute(solver, board))


def test_a_window_never_needs_more_passes_and_every_probability_is_still_the_models(memory):
    solver, _ = memory
    board = Board.from_answer("ABC AB")
    exact = solver.beam_search("p", board, beams=4, keep=1000)
    want = _brute(solver, board)
    for window in (2, 3, 8):
        wide = solver.beam_search("p", board, beams=4, keep=1000, window=window)
        assert wide.paths[0].text == exact.paths[0].text  # the best answer is still the best
        for p in wide.paths:
            total, stop = want[tuple(TOKENS.index(s.text) for s in p.steps)]
            assert math.isclose(p.logprob, total + stop, abs_tol=1e-5)
        assert len(wide.trace) <= len(exact.trace)  # never more passes (often the same: see _beam_search_lazy)


def test_a_window_with_room_for_every_candidate_is_the_whole_search(memory):
    solver, _ = memory
    board = Board.from_answer("ABC AB")
    _compare_to_brute(solver.beam_search("p", board, beams=10_000, keep=10_000, window=4), _brute(solver, board))


def test_a_margin_drops_candidates_far_behind_the_best_and_only_those(memory):
    solver, _ = memory
    board = Board.from_answer("ABC AB")
    wide = solver.beam_search("p", board, beams=10_000, keep=10_000)
    tight = solver.beam_search("p", board, beams=10_000, keep=10_000, margin=2.0)
    assert 0 < len(tight.paths) < len(wide.paths)
    assert tight.paths[0].text == wide.paths[0].text
    assert solver.beam_search("p", board, beams=10_000, keep=10_000, margin=1e9).paths == wide.paths or \
        [p.text for p in solver.beam_search("p", board, beams=10_000, keep=10_000, margin=1e9).paths] == \
        [p.text for p in wide.paths]


def test_the_lazy_search_matches_the_cached_one_even_when_beams_prune(memory):
    solver, _ = memory
    board = Board.from_answer("ABC AB")
    solver.lazy_beams = False
    old = solver.beam_search("p", board, beams=3, keep=100, expand=4)
    solver.lazy_beams = True
    new = solver.beam_search("p", board, beams=3, keep=100, expand=4)
    assert [(p.text, round(p.logprob, 4)) for p in old.paths] == [(p.text, round(p.logprob, 4)) for p in new.paths]
    assert old.words == new.words
    assert old.trace[0]["n_live"] == new.trace[0]["n_live"]


def test_a_window_needs_the_lazy_search(memory):
    solver, _ = memory
    solver.lazy_beams = False
    with pytest.raises(ValueError, match="lazy"):
        solver.beam_search("p", Board.from_answer("ABC AB"), window=2)
