"""The terminal side (wof.term): the loading icon, the result lines, and the questions.

Nothing here opens a real terminal. A ``FakeTty`` claims to be one so the spinner animates into a
string we can read back, and ``render`` replays the ``\\r`` / ``\\b`` the way a terminal would, so a
test can assert on the screen rather than on the byte stream.
"""

import io
import time

import pytest

from wof import term


class FakeTty:
    """A stream that says it's a terminal, so the spinner treats it as one."""

    def __init__(self, encoding: str = "utf-8"):
        self.encoding = encoding
        self._buffer = io.StringIO()

    def write(self, text: str) -> int:
        return self._buffer.write(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return True

    def getvalue(self) -> str:
        return self._buffer.getvalue()


def render(stream: str) -> str:
    """The screen a terminal would show for this byte stream (``\\r`` and ``\\b`` applied)."""
    lines, cur, col = [], [], 0
    for ch in stream:
        if ch == "\n":
            lines.append("".join(cur).rstrip())
            cur, col = [], 0
        elif ch == "\r":
            col = 0
        elif ch == "\b":
            col = max(0, col - 1)
        else:
            while len(cur) <= col:
                cur.append(" ")
            cur[col] = ch
            col += 1
    lines.append("".join(cur).rstrip())
    return "\n".join(lines)


@pytest.fixture(autouse=True)
def plain_environment(monkeypatch):
    """Neither of the opt-out variables set, whatever the machine running the tests has."""
    monkeypatch.delenv("WOF_NO_SPINNER", raising=False)
    monkeypatch.delenv("WOF_NONINTERACTIVE", raising=False)
    monkeypatch.setenv("TERM", "xterm")


# --- the spinner ----------------------------------------------------------------------------------

def test_a_redirected_run_gets_no_animation_at_all():
    """Output to a file or a pipe must stay clean: no frames, no carriage returns."""
    out = io.StringIO()  # isatty() is False
    spin = term.Spinner("working", stream=out)
    assert not spin.enabled
    spin.start()
    time.sleep(0.05)
    assert spin.stop() >= 0.0
    assert out.getvalue() == ""


def test_the_spinner_animates_on_a_terminal_and_leaves_the_line_empty():
    out = FakeTty()
    spin = term.Spinner("loading the model", stream=out, interval=0.01)
    spin.start()
    time.sleep(0.08)
    took = spin.stop()
    written = out.getvalue()
    assert any(frame in written for frame in term.FRAMES)  # it really drew
    assert "loading the model" in written
    assert render(written).strip() == ""  # ... and wiped the line on the way out
    assert took > 0


def test_the_label_can_change_while_it_spins():
    out = FakeTty()
    with term.spinner("turn 1", stream=out) as spin:
        spin.interval = 0.01
        time.sleep(0.05)
        spin.label = "turn 2"
        time.sleep(0.05)
    written = out.getvalue()
    assert "turn 1" in written and "turn 2" in written
    assert render(written).strip() == ""


def test_two_spinners_at_once_do_not_fight_over_the_line():
    """The second one stays silent rather than drawing over the first."""
    out = FakeTty()
    with term.spinner("outer", stream=out):
        with term.spinner("inner", stream=out):
            time.sleep(0.02)
    written = out.getvalue()
    assert "inner" not in written


def test_stopping_twice_and_never_starting_are_both_harmless():
    out = FakeTty()
    spin = term.Spinner("x", stream=out)
    assert spin.stop() >= 0  # never started
    spin.start()
    spin.stop()
    spin.stop()
    assert render(out.getvalue()).strip() == ""


# --- a step's result line -------------------------------------------------------------------------

def test_a_step_leaves_one_line_with_a_mark_a_value_and_a_note(capsys):
    with term.step("model", width=10) as s:
        s.ok("Qwen/Qwen2.5-1.5B", "already downloaded")
    assert capsys.readouterr().out == "  ✓ model       Qwen/Qwen2.5-1.5B   already downloaded\n"


def test_a_step_that_says_nothing_still_prints_a_tick(capsys):
    with term.step("puzzles"):
        pass
    assert capsys.readouterr().out.startswith("  ✓ puzzles")


def test_the_first_word_wins_so_a_step_prints_once(capsys):
    with term.step("judge") as s:
        s.skip("off")
        s.ok("on")  # too late: the step already said how it went
    assert capsys.readouterr().out == "  · judge  off\n"


def test_a_step_can_rename_itself_on_the_way_out(capsys):
    """load_model() spins on "loading X" and finishes as "X on cpu"."""
    with term.step("loading Qwen/Qwen2.5-1.5B") as s:
        s.label = "Qwen/Qwen2.5-1.5B on cpu"
        s.ok("151,000 tokens can appear in an answer")
    assert capsys.readouterr().out == ("  ✓ Qwen/Qwen2.5-1.5B on cpu  "
                                       "151,000 tokens can appear in an answer\n")


def test_a_step_that_raises_is_marked_failed_and_the_error_still_escapes(capsys):
    with pytest.raises(ValueError):
        with term.step("puzzles", width=8):
            raise ValueError("no such file")
    out = capsys.readouterr().out
    assert out == "  ✗ puzzles   FAILED   ValueError: no such file\n"


def test_a_quiet_step_prints_nothing(capsys):
    with term.step("loading", quiet=True) as s:
        s.ok("done")
    assert capsys.readouterr().out == ""


def test_only_a_slow_step_says_how_long_it_took():
    quick = term.Status("fast", show_seconds=1.0)
    assert quick.line("ok", "value", took=0.3) == "  ✓ fast  value"
    assert quick.line("ok", "value", took=4.0) == "  ✓ fast  value   (4.0s)"


# --- what the terminal can take -------------------------------------------------------------------

def test_a_terminal_that_cannot_encode_braille_gets_ascii():
    ascii_only = FakeTty(encoding="ascii")
    assert term.frames(ascii_only) == term.FRAMES_ASCII
    assert term.mark("ok", ascii_only) == "+" and term.mark("fail", ascii_only) == "x"
    assert term.frames(FakeTty()) == term.FRAMES and term.mark("ok", FakeTty()) == "✓"


def test_the_environment_can_switch_the_animation_off(monkeypatch):
    out = FakeTty()
    monkeypatch.setenv("WOF_NO_SPINNER", "1")
    assert not term.animates(out)
    monkeypatch.delenv("WOF_NO_SPINNER")
    assert term.animates(out)
    monkeypatch.setenv("TERM", "dumb")
    assert not term.animates(out)


def test_elapsed_reads_as_a_duration():
    assert term.elapsed(0.418) == "0.42s"
    assert term.elapsed(9.63) == "9.6s"
    assert term.elapsed(124.0) == "2m 04s"


def test_a_rule_is_eighty_columns_wide(capsys):
    term.rule("SETUP")
    line = capsys.readouterr().out.splitlines()[1]
    assert line.startswith("── SETUP ─") and len(line) == 80
    term.rule()
    assert capsys.readouterr().out == "─" * 80 + "\n"


# --- questions ------------------------------------------------------------------------------------

def test_a_question_with_nobody_to_answer_returns_the_default_immediately(monkeypatch):
    monkeypatch.setenv("WOF_NONINTERACTIVE", "1")
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("it asked anyway"))
    assert term.ask_yes_no("Enter a key now?") is False
    assert term.ask_yes_no("Check it?", default=True) is True
    assert term.ask_line("category: ", default="PHRASE") == "PHRASE"
    assert term.ask_secret() == ""


def test_yes_and_no_in_their_usual_spellings(monkeypatch):
    monkeypatch.setattr(term, "interactive", lambda *a: True)
    answers = iter(["y", "YES", "n", "No", "", "", "maybe", "y"])
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))
    assert [term.ask_yes_no("?") for _ in range(4)] == [True, True, False, False]
    assert term.ask_yes_no("?") is False  # Enter takes the default
    assert term.ask_yes_no("?", default=True) is True
    assert term.ask_yes_no("?") is True  # "maybe" is re-asked, not guessed at


def test_an_interrupted_question_is_a_no(monkeypatch):
    monkeypatch.setattr(term, "interactive", lambda *a: True)

    def interrupted(*a):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupted)
    assert term.ask_yes_no("Enter a key now?", default=True) is True  # ctrl-C = "leave it as it is"
    assert term.ask_line("category: ") == ""


def test_a_secret_is_read_without_echoing_it(monkeypatch):
    monkeypatch.setattr(term, "interactive", lambda *a: True)
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "  sk-test-123456  ")
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("a secret must not go through input()"))
    assert term.ask_secret("paste it: ") == "sk-test-123456"


def test_a_label_too_long_for_the_terminal_is_cut_rather_than_wrapped(monkeypatch):
    """A wrapped line can't be erased with one \\r, so it would leave half the label on screen."""
    import os
    import shutil

    monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback=(80, 24): os.terminal_size((30, 24)))
    out = FakeTty()
    with term.spinner("turn 7: the model is reading _____ ____ ______ ___", stream=out) as spin:
        spin.interval = 0.01
        time.sleep(0.05)
    drawn = [chunk for chunk in out.getvalue().split("\r") if chunk.strip()]
    assert drawn and all(len(chunk) < 30 for chunk in drawn)  # cut to fit the 30 columns it has
    assert render(out.getvalue()).strip() == ""  # and still erased cleanly
