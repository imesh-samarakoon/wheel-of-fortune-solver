"""What a turn looks like on the terminal: the four blocks, the columns, the bars. No model needed."""

import math

import pytest

from wof import show
from wof.board import Board
from wof.calling import Turn, make_turn
from wof.posterior import AnswerPosterior, Candidate, Unknown
from wof.puzzles import Clue, Puzzle

BOARD = Board("__A__ _A__", frozenset("AER"))


def rows_under(out: str, heading: str) -> list[str]:
    """The block printed under ``heading``, up to the blank line, without its prose lines."""
    lines = out.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    block = []
    for line in lines[start + 1:]:
        if not line.strip():
            break
        if not line[3].islower():  # "the true answer is ...", "filled: ..." are notes, not rows
            block.append(line)
    return block


def a_turn(**over) -> Turn:
    """The turn from the README: BLACK JACK ahead of the true SMALL TALK, and L called."""
    fields = dict(
        number=3, board=BOARD, n_candidates=58, entropy_bits=3.06,
        top=[("BLACK JACK", 0.298), ("SMALL TALK", 0.268), ("BLACK CATS", 0.081)],
        p_truth=0.268, truth_rank=2,
        presence={"L": 1.0, "K": 0.986, "B": 0.717}, expected_count={}, scores={},
        info={"seconds": 4.8}, called="L", p_called=1.0, expected_called=1.78, count=3, signal=0.083,
    )
    return Turn(**{**fields, **over})


def test_bar_is_as_long_as_the_probability():
    assert show.bar(1.0) == "█" * 20
    assert show.bar(0.5) == "█" * 10 + " " * 10
    assert show.bar(0.0) == " " * 20 and show.bar(math.nan) == " " * 20
    assert show.bar(-1.0) == " " * 20 and show.bar(2.0) == "█" * 20  # nothing runs off the end
    assert show.bar(0.5, width=10) == "█" * 5 + " " * 5
    eighth = show.bar(1 / 8 / 20)  # an eighth of one character, the finest it goes
    assert eighth.strip() == "▏" and len(eighth) == 20
    assert all(len(show.bar(p / 100)) == 20 for p in range(101))


def test_a_turn_prints_four_blocks_in_the_order_it_happens(capsys):
    show.print_turn(a_turn())
    out = capsys.readouterr().out
    heads = [line for line in out.splitlines() if line and not line.startswith((" ", "─"))]
    assert heads == ["Board:   __A__ _A__   7 letters hidden",
                     "Called:  A E R        not in puzzle: E R",
                     "Model's top answers, and probabilities:   (58 candidates, 3.06 bits)",
                     "Letter probabilities:",
                     "Decision: calls L"]
    assert "   Expected: 1.78 occurrences   (100.0% to be in the puzzle)" in out
    assert "   Reality:  appears 3x" in out
    assert "solve signal 0.083" in out


def test_a_minimal_turn_is_one_line_with_the_decision_and_mistakes_last(capsys):
    show.print_turn_minimal(a_turn(), mistakes=2)
    out = capsys.readouterr().out
    assert out == ("turn  3  __A__ _A__  called: A E R                 "
                   "calls L -- found 3x (mistakes so far: 2)\n")

    show.print_turn_minimal(a_turn(guess="SMALL TALK", guess_correct=True), mistakes=0)
    assert "guesses SMALL TALK -- RIGHT, wins (mistakes so far: 0)" in capsys.readouterr().out


def test_every_probability_is_in_the_same_column_with_a_bar(capsys):
    show.print_turn(a_turn())
    out = capsys.readouterr().out
    answers = rows_under(out, "Model's top answers")
    letters = rows_under(out, "Letter probabilities:")
    assert len(answers) == 3 and len(letters) == 3
    assert len({line.index("%") for line in answers + letters}) == 1  # one column for the whole turn
    assert all(line.split("%")[1].lstrip()[0] in "█▏▎▍▌▋▊▉" for line in answers + letters)
    assert answers[0].startswith("   BLACK JACK") and letters[0].startswith("   L ")


def test_the_true_answer_is_marked_where_it_is_or_said_to_be_missing(capsys):
    show.print_turn(a_turn())
    out = capsys.readouterr().out
    marked = [line for line in out.splitlines() if "the true answer" in line]
    assert len(marked) == 1 and marked[0].startswith("   SMALL TALK") and marked[0].endswith("<- the true answer")

    show.print_turn(a_turn(truth_rank=None, p_truth=0.0, info={"truth_logprob": -24.0, "top_logprob": -18.0}))
    out = capsys.readouterr().out
    assert "the true answer is not among the candidates" in out
    assert "the model rates it 0.00248x the top answer" in out  # scored on its own, for comparison

    show.print_turn(a_turn(truth_rank=9, p_truth=0.004), n_answers=2)
    assert "the true answer is rank 9, at 0.4%" in capsys.readouterr().out


def test_the_seconds_only_show_when_timing_is_asked_for(capsys):
    show.print_turn(a_turn())
    assert "4.8s" not in capsys.readouterr().out
    show.print_turn(a_turn(), timing=True)
    assert "4.8s" in capsys.readouterr().out


def test_a_guess_a_hold_back_and_a_full_board(capsys):
    show.print_turn(a_turn(called=None, guess="BLACK JACK", guess_correct=False))
    out = capsys.readouterr().out
    assert "Decision: solves with BLACK JACK" in out and "Reality:  WRONG" in out
    assert "Expected:" not in out  # no letter was called

    show.print_turn(a_turn(held_back=True, p_unknown=0.3))
    assert "Held back: sure enough to guess, but the top answer is only 30% likely" in capsys.readouterr().out

    full = Board.from_answer("SMALL TALK", set("SMALTK"))
    done = make_turn(9, AnswerPosterior(full, [Candidate(full.template, 0.0, "board")]), "SMALL TALK")
    show.print_turn(done)
    out = capsys.readouterr().out
    assert "Decision: nothing left to call, the board is full" in out
    assert "0.00 bits" in out and "-0.00" not in out  # one candidate: no negative zero
    assert "Letter probabilities" not in out and "solve signal" not in out


def test_the_none_of_these_share_gets_a_row_of_its_own(capsys):
    board = Board.from_answer("CAT", {"C"})
    unknown = Unknown(0.2, {"A": 0.3, "T": 0.3}, {"A": 0.3, "T": 0.3})
    post = AnswerPosterior(board, [Candidate("CAT", math.log(0.8))], unknown)
    show.print_turn(make_turn(0, post, "CAT"))
    rows = [line for line in capsys.readouterr().out.splitlines() if "%" in line and line.startswith("   ")]
    assert rows[0].startswith("   CAT") and "<- the true answer" in rows[0]
    assert rows[1].startswith("   (none of these)") and "20.0%" in rows[1]


def test_no_candidates_says_so_rather_than_printing_nothing(capsys):
    post = AnswerPosterior(BOARD, [])
    show.print_turn(make_turn(0, post, "SMALL TALK"))
    out = capsys.readouterr().out
    assert "(the search found nothing that fits the board)" in out
    assert "the true answer is not among the candidates" in out


def test_the_puzzle_header_lines_its_values_up(capsys):
    puzzle = Puzzle("SMALL TALK", Clue("THING", hint="chit-chat"), id="puzzle-23")
    show.print_puzzle(puzzle, puzzle.board("RSTLNE"), reveal_answer=True)
    out = capsys.readouterr().out
    assert "THE PUZZLE  (puzzle-23)" in out
    labelled = [line for line in out.splitlines() if ":" in line and not line.startswith("─")]
    assert [line.split(":")[0] for line in labelled] == ["Category", "Hint", "Board", "Called", "Solution"]
    assert all(line[9] == " " and line[10] != " " for line in labelled)  # every value in one column
    assert "4 hidden letters, 2 words" in out and "not in puzzle: E N R" in out
    assert "never shown to the model" in labelled[-1] and "SMALL TALK" in labelled[-1]
    show.print_puzzle(puzzle, puzzle.board())  # without the answer, which is the solver's own view
    assert "(hidden)" in capsys.readouterr().out


def test_fill_and_judge_lines_hide_their_seconds_too(capsys):
    fill = {"slots": [{"word": 1, "pattern": "S__LL", "confidence": 1.0, "locked": [(1, "TALK", 1.0)],
                       "contexts": ["Small Talk"], "tried": 90, "best": ("SWILL TALK", -22.0), "added": []}],
            "skipped": [], "top_logprob": -20.0, "seconds": 13.7}
    assert "13.7s" not in " ".join(show.fill_lines(fill))
    assert "13.7s" in " ".join(show.fill_lines(fill, timing=True))

    judge = {"name": "Fixed", "scores": {"BLACK JACK": 0.1}, "before": {"BLACK JACK": 0.3},
             "prior_unknown": 0.05, "unknown": 0.2, "real_rate": 0.9, "seconds": 0.6}
    show.print_turn(a_turn(info={"judge": judge, "fill": fill, "seconds": 4.8}))
    out = capsys.readouterr().out
    assert "Answer judge (Fixed):" in out and "0.6s" not in out and "13.7s" not in out
    assert "   filled: word 2 S__LL" in out and "10.0% real" in out


@pytest.mark.parametrize("n_letters", [1, 2, 26])
def test_the_number_of_rows_is_a_setting(capsys, n_letters):
    show.print_turn(a_turn(), n_answers=1, n_letters=n_letters)
    out = capsys.readouterr().out
    assert len(rows_under(out, "Model's top answers")) == 1
    assert len(rows_under(out, "Letter probabilities:")) == min(n_letters, 3)  # it only has three
