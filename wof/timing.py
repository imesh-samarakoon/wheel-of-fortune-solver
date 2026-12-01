"""A stopwatch on every step of a solve, from the board to the letter it calls.

On the show a contestant calls a letter in about 3-5 seconds. The solver takes a lot longer, and
"it's the model" is a guess, not a measurement: a turn is a prompt, a constrained beam search, a
re-score of last turn's answers, a few hundred whole-answer scores from the fill pass, a judge
request over the network, and a pile of plain Python over 150,000-token vocabularies. Any of those
can be the one that costs the seconds. This module says which, before anything is optimized.

**One lap per turn, a tree of spans inside it.** A span is a named step; spans nest, so each one
knows its own time and the time of the steps inside it:

    with timing.lap("turn 3", board.template):
        with timing.span("search"):
            with timing.span("forward", passes=1, rows=16):
                ...

``total`` is the step with everything inside it, ``self_seconds`` is only the part not attributed
to a child — the Python around the model calls, which is where surprises usually live. Spans also
carry **units** (``passes``, ``rows``, ``answers``, ``words``, ...) so a report can say seconds per
model pass, not just seconds.

**Off by default, and free when off.** ``span()`` on a disabled timer returns a shared no-op, so
the solver pays one attribute lookup per step. Turn it on with ``timing.enable()`` (``config.TIMING``
does it for ``play.py`` and ``explore.py``). Measured: 1.5 microseconds per span with timing on, 0.5
with it off. A turn opens a few hundred spans and takes seconds, and nothing is timed per token or
per candidate answer, so the measurement cannot move the numbers it reports.

**On a GPU, a span only owns its own time because the solver waits for the device.** CUDA and Apple's
MPS return from a model call as soon as the work is queued, and the real wait lands on whichever step
next reads a value back (``float()``, ``.tolist()``). ``LLMSolver._sync`` waits for the device at the
end of the model calls and cache copies while timing is on (never otherwise), so "forward" is the
model and the steps after it are only what they do themselves.

Everything here only records; ``show.print_timing`` formats it.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from dataclasses import dataclass, field

__all__ = ["Span", "Timer", "TIMER", "count", "disable", "enable", "enabled", "lap", "merge",
           "record", "span", "timed"]


# --- what a step cost ------------------------------------------------------------------------------

@dataclass(eq=False)  # identity, not field-by-field: two steps with the same numbers are still two steps
class Span:
    """One named step: its time, how many times it ran, and the steps inside it.

    ``seconds`` / ``calls`` are this step's own stopwatch, summed over every time it ran.
    ``units`` counts whatever the step wanted counted (model passes, batch rows, answers scored).
    ``children`` are the steps timed inside it, keyed by name in the order they first ran.
    """

    name: str
    note: str = ""  # a lap's label, e.g. the board it was timed on
    seconds: float = 0.0
    calls: int = 0
    units: dict[str, float] = field(default_factory=dict)
    children: dict[str, Span] = field(default_factory=dict)

    @property
    def inside(self) -> float:
        """Seconds the steps inside this one took."""
        return sum(c.total for c in self.children.values())

    @property
    def total(self) -> float:
        """Seconds for this step including everything inside it.

        A step that was never timed itself (a lap, which is only a container for its steps) reports
        what its children add up to.
        """
        return self.seconds if self.calls else self.inside

    @property
    def self_seconds(self) -> float:
        """Seconds in this step that no step inside it accounts for."""
        return max(self.total - self.inside, 0.0)

    def child(self, name: str) -> Span:
        """The step named ``name`` inside this one, created the first time it runs."""
        s = self.children.get(name)
        if s is None:
            s = self.children[name] = Span(name)
        return s

    def get(self, path: str) -> Span | None:
        """A step by path, ``lap.get("search/forward")``; ``None`` if it never ran."""
        node: Span | None = self
        for part in path.split("/"):
            node = node.children.get(part) if node else None
        return node

    def seconds_at(self, path: str) -> float:
        """``get(path).total``, or 0.0 if that step never ran (so a report can just add them up)."""
        node = self.get(path)
        return node.total if node else 0.0

    def rows(self, depth: int | None = None) -> list[tuple[int, Span]]:
        """This step and the ones inside it as ``(depth, span)``, slowest first at each level."""
        out = [(0, self)]
        if depth is not None and depth <= 0:
            return out
        for c in sorted(self.children.values(), key=lambda s: -s.total):
            out += [(d + 1, s) for d, s in c.rows(None if depth is None else depth - 1)]
        return out

    def everywhere(self, name: str) -> Span:
        """Every step called ``name`` anywhere inside this one, added up.

        ``lap.everywhere("forward")`` is all the time the model itself ran this turn, wherever the
        pass was made from -- the search, the fill pass, re-scoring a carried answer.
        """
        found = [s for _, s in self.rows() if s.name == name]
        return merge(found, name) if found else Span(name)

    def add(self, seconds: float, units: dict[str, float] | None = None) -> None:
        """Record one run of this step."""
        self.seconds += seconds
        self.calls += 1
        if units:
            _add(self.units, units)


def _add(into: dict[str, float], units: dict[str, float]) -> None:
    for k, v in units.items():
        into[k] = into.get(k, 0.0) + v


def merge(spans: list[Span], name: str = "total", note: str = "") -> Span:
    """One span tree that is the sum of several, e.g. every turn of a game added up."""
    out = Span(name, note)
    for s in spans:
        out.seconds += s.seconds
        out.calls += s.calls
        _add(out.units, s.units)
        for key, c in s.children.items():
            out.children[key] = merge([out.children[key], c], key) if key in out.children else merge([c], key)
    return out


# --- the stopwatch ---------------------------------------------------------------------------------

class _Off:
    """What a disabled timer hands back: a context manager that does nothing at all."""

    __slots__ = ()
    span: Span | None = None  # so ``with lap(...) as t: t.span`` reads as None rather than failing

    def __enter__(self) -> _Off:
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def count(self, **units: float) -> None:
        pass


_OFF = _Off()


class _Open:
    """A span being timed: started on ``__enter__``, recorded on ``__exit__``."""

    __slots__ = ("timer", "span", "units", "t0")

    def __init__(self, timer: Timer, span: Span, units: dict[str, float] | None = None):
        self.timer, self.span, self.units, self.t0 = timer, span, units, 0.0

    def __enter__(self) -> _Open:
        self.timer._stack.append(self.span)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> bool:
        elapsed = time.perf_counter() - self.t0
        stack = self.timer._stack
        for i in range(len(stack) - 1, -1, -1):  # also drops any span an exception left open inside this one
            if stack[i] is self.span:
                del stack[i:]
                break
        self.span.add(elapsed, self.units)
        return False

    def count(self, **units: float) -> None:
        """Count units the step only knows at the end (rows it ended up running, answers it kept)."""
        _add(self.span.units, units)


class Timer:
    """Laps and spans as they are measured. One module-level instance (``TIMER``) is the default.

    ``enabled``: off = every ``span`` is a no-op and nothing is stored. ``outside``: the name of the
    lap that collects steps timed before any turn starts (loading the model, reading the puzzles).
    """

    def __init__(self, enabled: bool = False, outside: str = "setup"):
        self.enabled = bool(enabled)
        self.outside = outside
        self.laps: list[Span] = []
        self._stack: list[Span] = []
        self._outside: Span | None = None

    # --- recording -------------------------------------------------------------------------------

    def lap(self, name: str, note: str = ""):
        """A new top-level section: one turn of a game. A lap opened inside one is just a span."""
        if not self.enabled:
            return _OFF
        if self._stack:
            return self.span(name)
        s = Span(name, note)
        self.laps.append(s)
        return _Open(self, s)

    def span(self, name: str, **units: float):
        """Time a step inside whatever is open, counting ``units`` (model passes, rows, answers)."""
        if not self.enabled:
            return _OFF
        parent = self._stack[-1] if self._stack else self._outside_lap()
        return _Open(self, parent.child(name), units or None)

    def count(self, **units: float) -> None:
        """Count units against the step currently being timed."""
        if self.enabled and self._stack:
            _add(self._stack[-1].units, units)

    def record(self, name: str, seconds: float, **units: float) -> None:
        """A step somebody else already measured (the judge keeps its own stopwatch on the network)."""
        if not self.enabled:
            return
        parent = self._stack[-1] if self._stack else self._outside_lap()
        parent.child(name).add(seconds, units or None)

    def _outside_lap(self) -> Span:
        if self._outside is None:
            self._outside = Span(self.outside)
            self.laps.append(self._outside)
        return self._outside

    # --- reading ---------------------------------------------------------------------------------

    def reset(self) -> None:
        """Forget everything measured so far."""
        self.laps, self._stack, self._outside = [], [], None

    def turns(self, since: int = 0) -> list[Span]:
        """The turn laps (every lap but the ``outside`` one), from lap ``since`` on."""
        return [s for s in self.laps[since:] if s is not self._outside]

    def setup(self) -> Span | None:
        """The lap holding the steps timed outside any turn, if any were."""
        return self._outside

    def total(self, since: int = 0) -> float:
        """Seconds in the turn laps from ``since`` on (setup excluded)."""
        return sum(s.total for s in self.turns(since))


TIMER = Timer()


def enable(on: bool = True) -> Timer:
    """Switch the default timer on (or off); returns it."""
    TIMER.enabled = bool(on)
    return TIMER


def disable() -> Timer:
    return enable(False)


def enabled() -> bool:
    return TIMER.enabled


def lap(name: str, note: str = ""):
    """``TIMER.lap``: a new turn's worth of timings."""
    return TIMER.lap(name, note)


def span(name: str, **units: float):
    """``TIMER.span``: time one step of the solve."""
    return TIMER.span(name, **units)


def count(**units: float) -> None:
    """``TIMER.count``: count units against the step being timed."""
    TIMER.count(**units)


def record(name: str, seconds: float, **units: float) -> None:
    """``TIMER.record``: a step measured elsewhere."""
    TIMER.record(name, seconds, **units)


def timed(name: str) -> Callable:
    """Time a whole function as one step: ``@timed("beam search")`` above its ``def``.

    For the steps a whole function already is, so timing them costs no indentation and the span
    appears wherever the function is called from.
    """

    def decorate(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with TIMER.span(name):
                return fn(*args, **kwargs)

        return wrapper

    return decorate
