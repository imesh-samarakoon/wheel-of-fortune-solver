"""The terminal side of the solver: a spinner while it works, and questions when it needs an answer.

Everything in the repo that makes you wait writes its progress through here, so a wait looks the
same wherever it happens — ``config.py`` working out what's installed, loading the model, a turn's
search in ``play.py``. One place to change the look, one place that knows about terminals.

Three things:

``spinner(label)`` / ``Spinner``
    A transient line — ``⠹ loading the model`` — that erases itself when the work is done and
    leaves nothing behind. For a wait the caller will print the result of anyway.

``step(label)``
    The same spinner, but it resolves into a result line: ``✓ torch / transformers   installed``.
    This is the shape ``python config.py`` uses for every setup check.

``ask_yes_no`` / ``ask_secret`` / ``ask_line``
    Questions, for when something is missing and the answer is one keystroke away (``config.py``
    offers to enter an API key rather than make you go and edit a file).

All of it degrades on purpose. No terminal (output redirected to a file, a notebook, CI) means no
animation and no questions: the spinner prints nothing and ``ask_*`` returns the default
immediately, so a script never hangs waiting for an answer nobody is there to give. A terminal
that can't encode ``⠹`` gets ASCII frames instead. Set ``WOF_NO_SPINNER=1`` to turn the animation
off everywhere, or ``WOF_NONINTERACTIVE=1`` to also stop the questions.
"""

from __future__ import annotations

import itertools
import os
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from typing import Iterator, TextIO

# Braille frames read as one dot travelling, which is what a wait feels like. The ASCII fallback is
# the classic 4-frame baton, for terminals whose encoding can't take the braille.
FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
FRAMES_ASCII = "|/-\\"

#: How a finished step is marked: done, failed, nothing-to-do, worth-a-look.
MARKS = {"ok": "✓", "fail": "✗", "skip": "·", "warn": "!"}
MARKS_ASCII = {"ok": "+", "fail": "x", "skip": "-", "warn": "!"}

INTERVAL = 0.08  # seconds a frame, i.e. a touch over 12 frames a second
RULE_WIDTH = 80

# Only one line of the terminal is ever being animated. A spinner started while another is running
# (a step that loads the model, which has a spinner of its own) stays silent instead of fighting it
# for the line.
_LIVE = threading.Lock()


# --- what this terminal can do --------------------------------------------------------------------

def can_unicode(stream: TextIO | None = None) -> bool:
    """Can this stream encode the braille frames and the tick, or do we fall back to ASCII?"""
    encoding = getattr(stream or sys.stdout, "encoding", None) or ""
    try:
        "⠹✓".encode(encoding or "ascii")
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def is_tty(stream: TextIO | None = None) -> bool:
    stream = stream or sys.stdout
    try:
        return bool(stream.isatty())
    except Exception:  # a stream object that doesn't answer isatty() isn't a terminal
        return False


def animates(stream: TextIO | None = None) -> bool:
    """Should a spinner animate? Only on a real terminal, and not if the environment says no."""
    if os.environ.get("WOF_NO_SPINNER") or os.environ.get("WOF_NONINTERACTIVE"):
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    return is_tty(stream)


def interactive(stream: TextIO | None = None) -> bool:
    """Is there someone there to answer a question? (Both ends have to be a terminal.)"""
    if os.environ.get("WOF_NONINTERACTIVE"):
        return False
    return is_tty(stream) and is_tty(sys.stdin)


def mark(kind: str = "ok", stream: TextIO | None = None) -> str:
    """``✓``/``✗``/``·``/``!``, or their ASCII stand-ins on a terminal that can't encode them."""
    table = MARKS if can_unicode(stream) else MARKS_ASCII
    return table.get(kind, table["ok"])


def frames(stream: TextIO | None = None) -> str:
    return FRAMES if can_unicode(stream) else FRAMES_ASCII


def elapsed(seconds: float) -> str:
    """A duration as it reads on a progress line: ``0.42s``, ``9.6s``, ``2m 04s``."""
    if seconds < 1:
        return f"{seconds:.2f}s"
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{int(seconds // 60)}m {int(seconds % 60):02d}s"


def rule(title: str = "", width: int = RULE_WIDTH, stream: TextIO | None = None) -> None:
    """A section heading: a blank line, then ``── TITLE ──────────`` out to ``width``."""
    stream = stream or sys.stdout
    print(f"\n── {title} " + "─" * max(0, width - 4 - len(title)) if title else "─" * width,
          file=stream)


# --- the spinner itself ---------------------------------------------------------------------------

class Spinner:
    """A one-line ``⠹ label`` animation on its own thread, which erases itself when stopped.

    ``label`` can be reassigned while it spins and the line follows along. Outside a terminal
    (``animates()`` is false) nothing is written at all, so redirecting output to a file leaves no
    carriage returns in it. Starting it twice, or stopping it twice, is harmless.
    """

    def __init__(self, label: str = "", *, stream: TextIO | None = None,
                 interval: float = INTERVAL, enabled: bool | None = None):
        self.stream = stream or sys.stdout
        self.label = label
        self.interval = interval
        self.enabled = animates(self.stream) if enabled is None else enabled
        self.frames = frames(self.stream)
        self.started: float | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._width = 0  # characters of the line currently on screen, so it can be wiped
        self._holding = False  # True when this spinner holds the one animated line

    # -- the animation
    def start(self) -> "Spinner":
        self.started = time.perf_counter()
        if not self.enabled or self._thread is not None:
            return self
        self._holding = _LIVE.acquire(blocking=False)
        if not self._holding:  # another spinner owns the line; stay quiet rather than garble it
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._spin, name="wof-spinner", daemon=True)
        self._thread.start()
        return self

    def _spin(self) -> None:
        for i in itertools.count():
            self._draw(f"{self.frames[i % len(self.frames)]} {self.label} ")
            if self._stop.wait(self.interval):
                break

    def _draw(self, text: str) -> None:
        width = shutil.get_terminal_size((80, 24)).columns
        if len(text) >= width:  # a long label must not wrap, or the erase would leave half of it
            text = text[:max(0, width - 1)]
        try:
            pad = max(0, self._width - len(text))
            self.stream.write("\r" + text + " " * pad + "\b" * pad)
            self.stream.flush()
        except (ValueError, OSError):  # the stream closed under us: stop trying to draw on it
            self._stop.set()
        self._width = len(text)

    def _erase(self) -> None:
        if self._width:
            try:
                self.stream.write("\r" + " " * self._width + "\r")
                self.stream.flush()
            except (ValueError, OSError):
                pass
            self._width = 0

    def stop(self, final: str | None = None) -> float:
        """Erase the line, print ``final`` in its place if given, and return the seconds taken."""
        took = 0.0 if self.started is None else time.perf_counter() - self.started
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2 * self.interval + 0.5)
            self._thread = None
        self._erase()
        if self._holding:
            self._holding = False
            _LIVE.release()
        if final is not None:
            print(final, file=self.stream, flush=True)
        self.started = None
        return took

    # -- so `with Spinner(...)` works too
    def __enter__(self) -> "Spinner":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


@contextmanager
def spinner(label: str = "", *, stream: TextIO | None = None) -> Iterator[Spinner]:
    """A wait that leaves nothing behind: ``with spinner("reading the word list"): ...``."""
    spin = Spinner(label, stream=stream).start()
    try:
        yield spin
    finally:
        spin.stop()


# --- a step that resolves into a result line ------------------------------------------------------

class Status:
    """The handle a ``step()`` body gets: rename the line, or finish it with a mark and a value.

    The body calls exactly one of ``ok`` / ``fail`` / ``skip`` / ``warn``; whichever it calls wins,
    and ``step`` finishes the line for it (as ``ok``) if the body says nothing. An exception that
    escapes the body marks the step failed with the exception's message, so a broken check prints a
    line like every other one instead of a traceback over a half-drawn spinner.
    """

    def __init__(self, label: str, *, width: int = 0, stream: TextIO | None = None,
                 show_seconds: float = 1.0, quiet: bool = False):
        self.stream = stream or sys.stdout
        self.width = width
        self.show_seconds = show_seconds  # steps quicker than this don't bother reporting a time
        self.quiet = quiet  # do the work, say nothing: for callers that print their own output
        self._spinner = Spinner(label, stream=self.stream, enabled=False if quiet else None)
        self.finished: str | None = None

    @property
    def label(self) -> str:
        return self._spinner.label

    @label.setter
    def label(self, text: str) -> None:
        """Rename the line, mid-wait or on the way out (``loading X`` → ``X on cpu``)."""
        self._spinner.label = text

    def line(self, kind: str, value: str = "", note: str = "", took: float | None = None) -> str:
        mk = mark(kind, self.stream)
        label = f"{self.label:<{self.width}}" if self.width else self.label
        text = f"  {mk} {label}" + (f"  {value}" if value else "")
        if note:
            text += f"   {note}"
        if took is not None and took >= self.show_seconds:
            text += f"   ({elapsed(took)})"
        return text

    def _finish(self, kind: str, value: str = "", note: str = "") -> None:
        if self.finished is not None:  # the body already said how it went; first word wins
            return
        self.finished = kind
        took = self._spinner.stop()
        if not self.quiet:
            print(self.line(kind, value, note, took), file=self.stream, flush=True)

    def ok(self, value: str = "", note: str = "") -> None:
        self._finish("ok", value, note)

    def fail(self, value: str = "", note: str = "") -> None:
        self._finish("fail", value, note)

    def skip(self, value: str = "", note: str = "") -> None:
        self._finish("skip", value, note)

    def warn(self, value: str = "", note: str = "") -> None:
        self._finish("warn", value, note)


@contextmanager
def step(label: str, *, width: int = 0, stream: TextIO | None = None,
         show_seconds: float = 1.0, quiet: bool = False) -> Iterator[Status]:
    """Spin on ``label`` while the body runs, then print one result line for it.

        with term.step("model", width=22) as s:
            s.ok(config.MODEL, "already downloaded")

    ``width`` pads the label so a column of steps lines up. ``show_seconds``: only steps that took
    at least this long say how long they took (a check that was instant doesn't need a time).
    ``quiet``: run the body with no spinner and no result line, for a caller that was asked to keep
    silent (``config.load_model(quiet=True)``).
    """
    status = Status(label, width=width, stream=stream, show_seconds=show_seconds, quiet=quiet)
    status._spinner.start()
    try:
        yield status
    except Exception as e:
        status.fail("FAILED", f"{type(e).__name__}: {e}")
        raise
    else:
        status.ok()


# --- questions ------------------------------------------------------------------------------------

def _prompt(question: str, *, secret: bool = False) -> str | None:
    """Ask, and return None if there's nobody to ask or they interrupted."""
    if not interactive():
        return None
    try:
        if secret:
            import getpass

            return getpass.getpass(question)
        return input(question)
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def ask_yes_no(question: str, default: bool = False) -> bool:
    """``Enter a key now? [y/N]`` — returns ``default`` outside a terminal, so scripts don't hang."""
    suffix = " [Y/n] " if default else " [y/N] "
    while True:
        answer = _prompt(f"  {question}{suffix}")
        if answer is None:
            return default
        answer = answer.strip().lower()
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("  (y or n)")


def ask_line(question: str, default: str = "") -> str:
    answer = _prompt(f"  {question}")
    return default if answer is None else (answer.strip() or default)


def ask_secret(question: str = "paste the value (it won't be echoed): ") -> str:
    """A value that shouldn't appear on screen or in the shell's history, e.g. an API key."""
    answer = _prompt(f"  {question}", secret=True)
    return "" if answer is None else answer.strip()
