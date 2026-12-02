"""play.py around the model: that a game prints its turns, and that the waits get a spinner.

A stub solver stands in for the real one (tests never load a model), so what's checked here is the
wiring: the loading icon starts and stops around each turn, says which board the model is on, and
stays silent when output isn't a terminal.
"""

import argparse

import pytest

import config
import play
from wof import term
from wof.puzzles import from_text
from wof.search import Path, SearchResult, TokenStep


class Stub:
    """Finds SMALL TALK and one near-miss, with no model anywhere near it."""

    model_name = "stub"

    def warm_prompt(self, prompt, shared=None):
        pass

    def beam_search(self, prompt, board, **kwargs):
        found = [("SMALL TALK", -2.0), ("BLACK JACK", -2.4)]
        paths = [Path(t, [TokenStep(" " + t, s, 0.0)]) for t, s in found if board.consistent(t)]
        return SearchResult("beam", prompt, board, paths)

    def score(self, prompt, board, text, case=None):
        return Path(text, [TokenStep(" " + text, -1.0, 0.0)])

    def score_many(self, prompt, board, texts, **kwargs):
        return [self.score(prompt, board, t) for t in texts]


class RecordingSpinner:
    """Stands in for term.Spinner and keeps every label it was asked to show."""

    labels: list[str] = []

    def __init__(self, label="", **kwargs):
        self.label = label
        self.running = False

    def start(self):
        self.running = True
        RecordingSpinner.labels.append(self.label)
        return self

    def stop(self, final=None):
        self.running = False
        return 0.0


@pytest.fixture
def one_puzzle(monkeypatch):
    monkeypatch.setattr(config, "FILL_SLOTS", False)
    monkeypatch.setattr(config, "USE_JUDGE", False)
    monkeypatch.setattr(config, "CARRY", 0)
    return from_text("SMALL TALK", "PHRASE")


def args(**over):
    return argparse.Namespace(**{"called": "", "quiet": False, "verbose": False,
                                 "score_truth": True, **over})


def test_a_game_prints_one_minimal_line_per_turn_by_default(one_puzzle, capsys):
    play.play_one(one_puzzle, Stub(), config.puzzles(), args(), judge=None, vocab=None)
    out = capsys.readouterr().out
    assert "── TURN 1 " not in out and "GAME SUMMARY" not in out  # that's --verbose's job
    assert "turn  1" in out and "mistakes so far:" in out and "SMALL TALK" in out
    assert "\r" not in out  # not a terminal, so no spinner was drawn into the output


def test_a_game_ends_with_one_summary_line_by_default(one_puzzle, capsys):
    play.play_one(one_puzzle, Stub(), config.puzzles(), args(), judge=None, vocab=None)
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("Solved in 2 turns, with 0 mistakes. Took ") and last.endswith("s per turn")


def test_a_verbose_game_prints_its_turns_and_its_summary(one_puzzle, capsys):
    play.play_one(one_puzzle, Stub(), config.puzzles(), args(verbose=True), judge=None, vocab=None)
    out = capsys.readouterr().out
    assert "── TURN 1 " in out and "GAME SUMMARY" in out and "SMALL TALK" in out
    assert "\r" not in out  # not a terminal, so no spinner was drawn into the output


def test_the_spinner_names_the_board_the_model_is_working_on(one_puzzle, monkeypatch):
    """Each turn's wait says which board it is: the first one, then the board after each call."""
    RecordingSpinner.labels = []
    monkeypatch.setattr(term, "Spinner", RecordingSpinner)
    play.play_one(one_puzzle, Stub(), config.puzzles(), args(), judge=None, vocab=None)
    assert RecordingSpinner.labels == ["turn 1: the model is reading _____ ____",
                                       "turn 2: the model is reading ___LL __L_"]
    # ... and no "turn 3": the game ended on turn 2, so there is no next board to wait for


def test_a_quiet_game_spins_once_with_the_puzzle_on_the_line(one_puzzle, monkeypatch, capsys):
    RecordingSpinner.labels = []
    monkeypatch.setattr(term, "Spinner", RecordingSpinner)
    play.play_one(one_puzzle, Stub(), config.puzzles(), args(quiet=True), judge=None, vocab=None,
                  label="  1/2  ")
    assert RecordingSpinner.labels == ["  1/2  SMALL TALK [PHRASE]: playing"]
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "SMALL TALK" in out  # one line for the whole game


# --- --batch: the table --compare prints, for one solver version --------------------------------------

@pytest.fixture
def two_puzzles(monkeypatch):
    monkeypatch.setattr(config, "FILL_SLOTS", False)
    monkeypatch.setattr(config, "USE_JUDGE", False)
    monkeypatch.setattr(config, "CARRY", 0)
    monkeypatch.setattr(config, "load_model", lambda verbose=False, **kw: Stub())
    monkeypatch.setattr(config, "make_judge", lambda quiet=False: None)
    return [from_text("SMALL TALK", "PHRASE"), from_text("BLACK JACK", "THING")]


def batch_args(**over):
    return args(quiet=False, **over)


def test_a_batch_prints_a_row_per_puzzle_then_the_averages(two_puzzles, capsys):
    play.batch_run(two_puzzles, config.puzzles(), batch_args())
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert lines[0].split() == ["puzzle", "category", "turns", "mistakes", "sec/turn"]  # no solver-version column
    assert lines[1].startswith("SMALL TALK") and "PHRASE" in lines[1]
    assert lines[2].startswith("BLACK JACK") and "THING" in lines[2]
    assert lines[3].split() == ["turns", "mistakes", "sec/turn", "solved"]
    assert lines[4].split()[-1] == "2/2"
    assert not any("turn  1" in ln or "Solved in" in ln for ln in lines)  # no transcript, no per-game line


def test_a_batch_table_lines_up_like_compares(two_puzzles, capsys):
    play.batch_run(two_puzzles, config.puzzles(), batch_args())
    header, first, _ = capsys.readouterr().out.splitlines()[:3]
    # every value starts at the character its column's header starts at
    assert first[header.index("category"):].startswith("PHRASE")
    assert first[header.index("turns")] == "2"
    assert first[header.index("mistakes")] == "0"


def test_a_batch_rows_appear_as_each_puzzle_finishes(two_puzzles, capsys, monkeypatch):
    printed = []  # everything on screen at the moment each puzzle is about to start
    so_far = ""
    real = play.play_one

    def spy(puzzle, *a, **kw):
        nonlocal so_far
        so_far += capsys.readouterr().out
        printed.append(so_far.splitlines())
        return real(puzzle, *a, **kw)

    monkeypatch.setattr(play, "play_one", spy)
    play.batch_run(two_puzzles, config.puzzles(), batch_args())
    assert len(printed[0]) == 1 and printed[0][0].startswith("puzzle")  # just the header
    assert len(printed[1]) == 2 and printed[1][1].startswith("SMALL TALK")  # the first row, before the second game


def test_a_batch_with_timing_ends_with_the_step_breakdown(two_puzzles, capsys, monkeypatch):
    from wof import timing

    monkeypatch.setattr(config, "TIMING", True)
    timing.TIMER.reset()
    timing.enable()
    try:
        play.batch_run(two_puzzles, config.puzzles(), batch_args())
    finally:
        timing.disable()
        timing.TIMER.reset()
    out = capsys.readouterr().out
    assert "TIMING -- where the turns spent their time" in out
    assert "2 puzzles  (" in out and "s/turn average)" in out
    assert "step" in out and "share" in out and "choose a letter" in out


def test_a_single_puzzle_is_still_one_game_not_a_table(two_puzzles, capsys, monkeypatch):
    ran = []
    monkeypatch.setattr(play, "batch_run", lambda *a, **kw: ran.append(a))
    play.main(["--answer", "SMALL TALK"])
    assert ran == [] and "Solved in 2 turns" in capsys.readouterr().out


def test_several_puzzles_go_to_the_batch_table(two_puzzles, monkeypatch):
    ran = []
    monkeypatch.setattr(play, "batch_run", lambda chosen, puzzles, args: ran.append(len(chosen)))
    play.main(["--batch", "3", "--seed", "1"])
    assert ran == [3]
