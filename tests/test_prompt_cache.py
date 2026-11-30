"""Keeping the prompt's KV cache instead of rebuilding it for every call. No model needed.

What is tested here is the bookkeeping: which prompts are kept, which are evicted, that a caller
is handed a copy and never the solver's own cache, and that a turn warms the cache once with the
part of the prompt that stays the same all game. The ``_encode_prompt`` that would run the model
is replaced by a stub that records what it was asked for.

That the kept cache gives the same answers as rebuilding it needs the real model, so it is measured
rather than tested: with ``Qwen2.5-1.5B``, a 16-beam search on ``A WISH COME TRUE`` finds the same
64 answers in the same order either way, and the largest difference in any answer's log P is
2.6e-05 (``docs/how-it-works.md`` section 9). ``config.PROMPT_CACHE = 0`` keeps the old path for
anyone who needs those numbers bit for bit.
"""

import pytest

from wof.board import Board
from wof.calling import LLMTurnSolver
from wof.puzzles import Clue, Puzzle
from wof.search import LLMSolver, Path, SearchResult, TokenStep


class FakeCache:
    """Stands in for a KV cache: it only has to be copyable and tell copies apart."""

    def __init__(self, prompt: str):
        self.prompt, self.copies = prompt, 0

    def __deepcopy__(self, memo):
        out = FakeCache(self.prompt)
        out.copies = self.copies + 1
        return out


@pytest.fixture
def solver():
    """An ``LLMSolver`` with no model behind it: only the prompt-cache bookkeeping is exercised."""
    s = LLMSolver.__new__(LLMSolver)
    s.prompt_cache, s._prompts, s.asked = 2, {}, []

    def encode_prompt(prompt, shared=None):
        s.asked.append((prompt, shared))
        return f"logp({prompt})", FakeCache(prompt)

    s._encode_prompt = encode_prompt
    return s


def test_a_turns_calls_run_the_prompt_once_and_copy_it_after(solver):
    logp, cache = solver._start("PROMPT")
    assert solver.asked == [("PROMPT", None)] and logp == "logp(PROMPT)"
    assert cache.copies == 1  # a copy, not the solver's own: the caller writes into what it gets
    again, cache2 = solver._start("PROMPT")
    assert solver.asked == [("PROMPT", None)]  # not run again
    assert again == logp and cache2.copies == 1 and cache2 is not cache
    assert solver._prompts["PROMPT"][1].copies == 0  # ... and the kept one was never handed out


def test_warming_keeps_the_shared_part_and_extends_it_next_turn(solver):
    solver.warm_prompt("SHARED+turn0", shared="SHARED")
    assert solver.asked == [("SHARED", None), ("SHARED+turn0", "SHARED")]
    solver.warm_prompt("SHARED+turn0", shared="SHARED")  # already there: nothing to do
    assert len(solver.asked) == 2
    # the next turn only runs its own block, built on the shared part that is still kept
    solver.warm_prompt("SHARED+turn1", shared="SHARED")
    assert solver.asked[-1] == ("SHARED+turn1", "SHARED")
    assert [p for p, _ in solver.asked].count("SHARED") == 1
    # with room for two, the shared part survives and the stale turn is the one dropped
    assert set(solver._prompts) == {"SHARED", "SHARED+turn1"}


def test_the_oldest_prompt_is_dropped_and_recomputed_if_asked_for_again(solver):
    for turn in range(3):
        solver.warm_prompt(f"SHARED+turn{turn}", shared="SHARED")
    assert set(solver._prompts) == {"SHARED", "SHARED+turn2"}
    solver._start("SHARED+turn0")  # evicted, so it runs again
    assert solver.asked[-1] == ("SHARED+turn0", None)
    solver.forget_prompts()
    assert solver._prompts == {}


def test_nothing_is_kept_when_the_cache_is_switched_off(solver):
    solver.prompt_cache = 0
    solver.warm_prompt("PROMPT", shared="SHA")
    assert solver.asked == []  # nothing to warm
    logp, cache = solver._start("PROMPT")
    assert solver.asked == [("PROMPT", None)] and cache.copies == 0  # the caller gets the original
    solver._start("PROMPT")
    assert len(solver.asked) == 2 and solver._prompts == {}  # ... and it is run again every time


# --- the turn that warms it ------------------------------------------------------------------------

class RecordingSolver:
    """Records the prompts a turn asks about; "finds" one answer so the turn has a posterior."""

    model_name = "recording"

    def __init__(self):
        self.warmed = []

    def warm_prompt(self, prompt, shared=None):
        self.warmed.append((prompt, shared))

    def beam_search(self, prompt, board, **kwargs):
        paths = [Path("Small Talk", [TokenStep(" Small Talk", -1.0, 0.0)])]
        return SearchResult("beam", prompt, board, [p for p in paths if board.consistent(p.answer)])

    def score_many(self, prompt, board, texts, **kwargs):
        return [Path(t, [TokenStep(" " + t, -2.0, 0.0)]) for t in texts]

    def score(self, prompt, board, text, case=None):
        return self.score_many(prompt, board, [text])[0]


EXAMPLES = [Puzzle("BURT LANCASTER", Clue("PERSON", year="1983"))]


def test_a_turn_warms_its_prompt_once_with_the_part_that_stays_the_same():
    solver = RecordingSolver()
    look = LLMTurnSolver(solver, Clue("PHRASE"), EXAMPLES)
    board = Board.from_answer("SMALL TALK")
    look(board)
    (prompt, shared), = solver.warmed
    assert prompt == look.prompt(board) == "".join(look.prompt_parts(board))
    assert prompt.startswith(shared) and "Burt Lancaster" in shared
    assert "Board: _____ ____" not in shared  # the target's own block is the part left over
    # a later board shares the same prefix, so only its own block is new
    look(board.reveal("A", "SMALL TALK"))
    assert solver.warmed[1][1] == shared and solver.warmed[1][0] != prompt


def test_a_turn_warms_nothing_shared_when_the_examples_change_every_turn():
    """``example_reveal="same"`` rebuilds the examples' boards from this board, so there is no
    part of the prompt to keep between turns -- and warming one would cost a pass for nothing."""
    solver = RecordingSolver()
    look = LLMTurnSolver(solver, Clue("PHRASE"), EXAMPLES, example_reveal="same")
    look(Board.from_answer("SMALL TALK"))
    (prompt, shared), = solver.warmed
    assert prompt and shared is None


def test_carried_answers_are_scored_in_one_batch():
    """Answers carried from last turn go through the model together, not one pass each."""
    solver = RecordingSolver()
    batches = []
    # this turn's search writes something else, so last turn's answer is the one carried over
    found = [["Small Talk"], ["Chair Band"]]
    solver.beam_search = lambda prompt, board, **kw: SearchResult(
        "beam", prompt, board, [Path(t, [TokenStep(" " + t, -1.0, 0.0)]) for t in found.pop(0)])
    solver.score_many = lambda prompt, board, texts, **kw: (
        batches.append(list(texts)) or [Path(t, [TokenStep(" " + t, -2.0, 0.0)]) for t in texts])
    look = LLMTurnSolver(solver, Clue("PHRASE"), EXAMPLES, carry=10)
    board = Board.from_answer("SMALL TALK")
    look(board)                                        # nothing to carry yet
    assert batches == []
    post, _ = look(board.reveal("A", "SMALL TALK"))    # SMALL TALK still fits __A__ _A__
    assert batches == [["Small Talk"]]                 # one call for every carried answer
    assert set(post.answers) == {"SMALL TALK", "CHAIR BAND"}
