"""The step stopwatch (wof.timing): nesting, units, merging, and a game's per-turn laps. No model."""

import math
import time

import pytest

from wof import show, timing
from wof.board import Board
from wof.calling import play_letters
from wof.posterior import AnswerPosterior, Candidate
from wof.timing import Span, Timer, merge


@pytest.fixture
def timer():
    """A timer of this test's own, and the global one switched off again afterwards."""
    was = timing.TIMER.enabled
    timing.TIMER.enabled = False
    yield Timer(enabled=True)
    timing.TIMER.enabled = was


def busy(seconds: float = 0.01) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def test_spans_nest_and_a_step_knows_its_own_time(timer):
    with timer.lap("turn 0", "___"):
        with timer.span("search"):
            busy(0.02)
            with timer.span("forward", passes=1, rows=4):
                busy(0.02)
    lap = timer.laps[0]
    assert (lap.name, lap.note) == ("turn 0", "___")
    search = lap.get("search")
    assert search.total >= 0.04 and search.calls == 1
    assert search.self_seconds >= 0.015  # the part not inside "forward"
    assert math.isclose(search.total, search.self_seconds + search.inside, rel_tol=1e-6)
    assert search.get("forward").units == {"passes": 1, "rows": 4}
    assert lap.seconds_at("search/forward") == search.get("forward").total
    assert lap.seconds_at("search/nothing like it") == 0.0  # a step that never ran reads as zero
    assert lap.calls == 1 and lap.total >= search.total  # the lap is timed around its steps


def test_a_step_that_runs_many_times_adds_up(timer):
    with timer.lap("turn 0"):
        for _ in range(3):
            with timer.span("forward", passes=1) as t:
                t.count(rows=8)
    forward = timer.laps[0].get("forward")
    assert forward.calls == 3 and forward.units == {"passes": 3, "rows": 24}
    assert forward.total / forward.calls <= forward.total


def test_steps_outside_a_lap_land_in_the_setup_lap(timer):
    with timer.span("load weights"):
        busy(0.01)
    with timer.lap("turn 0"):
        with timer.span("search"):
            pass
    assert timer.setup() is timer.laps[0] and timer.setup().get("load weights").calls == 1
    assert [s.name for s in timer.turns()] == ["turn 0"]  # setup is not a turn
    assert timer.total() == timer.laps[1].total  # ... and doesn't count towards the turns


def test_an_exception_closes_the_steps_it_escaped(timer):
    with pytest.raises(ValueError):
        with timer.lap("turn 0"):
            with timer.span("search"):
                raise ValueError("boom")
    assert timer._stack == []
    assert timer.laps[0].get("search").calls == 1
    with timer.lap("turn 1"):  # and the next lap is a lap, not a child of the broken one
        pass
    assert [s.name for s in timer.turns()] == ["turn 0", "turn 1"]


def test_a_disabled_timer_records_nothing_and_costs_nothing(timer):
    off = Timer(enabled=False)
    with off.lap("turn 0") as lap:
        with off.span("search", passes=1) as t:
            t.count(rows=1)
        off.count(rows=1)
        off.record("judge", 1.0)
    assert off.laps == [] and off.turns() == [] and off.total() == 0.0
    assert lap.span is None  # so a caller can store it either way


def test_recorded_and_counted_time_lands_on_the_open_step(timer):
    with timer.lap("turn 0"):
        timer.record("wait for the judge", 0.5, requests=2)
        with timer.span("search"):
            timer.count(answers=12)
    lap = timer.laps[0]
    assert lap.get("wait for the judge").total == 0.5
    assert lap.get("wait for the judge").units == {"requests": 2}
    assert lap.get("search").units == {"answers": 12}


def test_merge_adds_trees_and_everywhere_finds_a_step_at_any_depth():
    def lap(name, seconds):
        s = Span(name)
        s.add(seconds)
        inner = s.child("search")
        inner.add(seconds, {"answers": 2})
        inner.child("forward").add(seconds / 2, {"passes": 3})
        s.child("fill a word").child("forward").add(seconds / 4, {"passes": 1})
        return s

    whole = merge([lap("turn 0", 1.0), lap("turn 1", 3.0)], "turn")
    assert whole.calls == 2 and whole.total == 4.0
    assert whole.get("search").units == {"answers": 4}
    assert whole.get("search/forward").total == 2.0
    model = whole.everywhere("forward")  # both the search's and the fill pass's
    assert model.calls == 4 and model.units == {"passes": 8}
    assert model.total == pytest.approx(2.0 + 1.0)


def test_timed_decorator_times_the_whole_function(timer):
    timing.TIMER.enabled = True

    @timing.timed("score one answer")
    def score():
        busy(0.01)
        return 7

    with timing.lap("turn 0"):
        assert score() == 7
    assert timing.TIMER.turns()[-1].get("score one answer").calls == 1


# --- a whole game ----------------------------------------------------------------------------------

WEIGHTS = {"CAT": 0.5, "BAT": 0.3, "HAT": 0.15, "RAT": 0.05}


def look(board: Board):
    with timing.span("beam search"):
        with timing.span("forward", passes=2, rows=32):
            busy(0.005)
    return AnswerPosterior(board, [Candidate(a, math.log(w)) for a, w in WEIGHTS.items()])


def test_a_game_gets_one_lap_per_turn_and_each_turn_keeps_its_own(timer):
    timing.TIMER.reset()
    timing.enable()
    try:
        game = play_letters("HAT", look)
    finally:
        timing.disable()
    laps = timing.TIMER.turns()
    assert [s.name for s in laps] == [f"turn {t.number}" for t in game.turns]
    assert [s.note for s in laps] == [t.board.template for t in game.turns]
    assert all(t.info["timing"] is lap for t, lap in zip(game.turns, laps))
    # the last turn sees a full board, so it needs no model run
    assert laps[-1].get("beam search") is None and laps[0].get("beam search/forward").calls == 1
    # the steps a turn is made of, whoever ran them
    assert laps[0].get("record the turn/P(letter in puzzle)").calls == 1
    assert laps[0].get("choose a letter") is not None
    assert timing.TIMER.total() == pytest.approx(sum(s.total for s in laps))


def test_the_report_prints_every_step_and_says_so_when_there_is_nothing(capsys):
    timing.TIMER.reset()
    timing.enable()
    try:
        play_letters("HAT", look)
    finally:
        timing.disable()
    show.print_timing(label="HAT")
    out = capsys.readouterr().out
    assert "TIMING   HAT" in out and "3-5s" in out
    assert "beam search" in out and "forward" in out and "per turn" in out
    assert "160 rows" in out  # the units the steps counted, added up over the turns

    timing.TIMER.reset()
    show.print_timing()
    assert "nothing was timed" in capsys.readouterr().out


def test_the_report_cuts_off_at_a_depth_and_a_floor():
    lap = Span("turn 0", "___")
    lap.add(2.0)
    lap.child("search").add(2.0)
    lap.get("search").child("forward").add(1.5)
    lap.child("choose a letter").add(0.01)
    names = [line.split()[0] for line in show.timing_table(lap, depth=1)[1:]]
    assert names == ["turn", "search", "choose"]  # "forward" is a level deeper
    assert "choose a letter" not in "".join(show.timing_table(lap, min_seconds=0.1))


def test_the_judge_pass_is_timed_as_its_own_step(timer):
    from wof import judge as judge_mod
    from wof.calling import LLMTurnSolver
    from wof.puzzles import Clue

    board = Board.from_answer("CAT", {"C"})
    post = AnswerPosterior(board, [Candidate("CAT", math.log(0.9)), Candidate("COT", math.log(0.1))])
    look = LLMTurnSolver(None, Clue("PHRASE"), judge=judge_mod.FixedJudge({"CAT": 0.95, "COT": 0.02}))
    timing.TIMER.reset()
    timing.enable()
    try:
        with timing.lap("turn 0", board.template):
            new, info = look._judged(post, {})
    finally:
        timing.disable()
    assert new.top(1)[0][0] == "CAT"
    lap = timing.TIMER.turns()[0]
    judged = lap.get("the answer judge")
    assert judged.calls == 1 and judged.units == {"answers": 2}  # both candidates were asked about
    assert judged.get("reweight the answers").calls == 1
    assert info["seconds"] <= judged.total  # the judge's own stopwatch agrees with the span
