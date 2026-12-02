"""Every setting the solver has, in one place. Edit a value, re-run — nothing else to change.

``explore.py`` and ``play.py`` both read this file, so a change here applies to both. Run

    python config.py

to check your setup and print the current settings. Each check spins while it runs (``wof/term.py``,
the same loading icon the rest of the repo uses) and resolves into one line: is torch installed, is
the model downloaded, is the answer judge's key set, do the puzzles load.

Anything missing, it then offers to fix **in the terminal**, so you don't have to come back here
with an editor: enter a TypeSafe API key (saved to a git-ignored ``.env``, which this file reads on
every run), download the model, install the packages, or turn a setting off in this file.

Each section below says what the setting does and what the interesting alternatives are; the
defaults are the ones that worked best in practice.
"""

from __future__ import annotations

import os
import re
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
CONFIG_FILE = Path(__file__).resolve()      # this file, which the CLI can edit for you
ENV_FILE = HERE / ".env"                    # secrets, git-ignored, read on import (``load_env_file``)
REQUIREMENTS = HERE / "requirements.txt"

# =====================================================================================
# 1. THE MODEL
# =====================================================================================
# Any causal language model on Hugging Face. Use a BASE model, not an "-Instruct" / chat one: the
# prompt is a plain list of solved puzzles for it to continue, not a conversation.
#
#   Qwen/Qwen2.5-0.5B   ~1 GB download, fastest, noticeably worse at long phrases
#   Qwen/Qwen2.5-1.5B   ~3 GB, the default: the smallest one that solves real puzzles
#   Qwen/Qwen2.5-7B     ~15 GB and ~30 GB of RAM in float32; clearly better if you have the room
#
# The first run downloads it (see docs/setup.md). Nothing else needs changing when you swap it.
MODEL = "Qwen/Qwen2.5-1.5B"

# None = CUDA if you have it, else Apple Silicon ("mps"), else CPU. Force it with "cpu"/"cuda"/"mps".
DEVICE = None

# Numeric precision of the model: "float16" (the default here), "bfloat16", "float32", or None = float32 on
# a CPU or a Mac's GPU ("mps") and the model's own on CUDA. Half precision moves half as many bytes per
# weight and per cached key, and a GPU multiplies it faster. The price is the log-probabilities: on the
# 0.5B and 1.5B models float16 moved an answer's log P by up to ~0.04-0.07 nats (the same top answer, the
# same top ten, no nan), while bfloat16 moved it by up to ~0.6 (0.5B) and 9-18 (1.5B) and lost answers from
# the beam, so float16 is the one to use; "bfloat16" also needs a recent macOS and chip. If a model ever
# produces nan with float16 (it overflows its range), use "float32".
# On a plain CPU half precision is no faster and can be slower than float32; this default is for a GPU.
DTYPE = "float16"

# How many prompts' KV caches the model keeps. A turn asks the model for the same prompt several
# times — the beam search, the fill pass, every answer carried from last turn — and each of those
# used to put the whole prompt through the model again: measured at 1.8 s a time with the 1.5B model
# against 3 ms to copy a cache it already has. 2 keeps this turn's prompt and the part every turn
# shares (the header and the worked examples), so each turn only runs its own board line.
# The cost is memory: ~14 MB per prompt for the 1.5B model in float32, on the GPU if you have one.
# 0 = run the prompt again for every call, as it did before this was here. Reusing a cache changes
# the answers' log-probabilities by ~2e-5 (the same tokens, in differently shaped matmuls), so 0 is
# also the setting that reproduces numbers measured before it, bit for bit.
PROMPT_CACHE = 2

# =====================================================================================
# 2. THE PUZZLES AND THE PROMPT
# =====================================================================================
# None = the bundled data/puzzles.json. Point it at your own file in the same shape to use yours
# (see wof/puzzles.py for the format).
PUZZLES_FILE = None

# The word list the fill-one-word pass draws on (section 4), on top of the words that appear in the
# example answers themselves. None = the example answers only, which is a few hundred words and
# thin. The bundled data/words.txt is 43,653 common English words; point this at your own file (one
# word per line, "#" comments ignored) to use that instead.
FILL_WORDS_FILE = HERE / "data" / "words.txt"

# How many solved puzzles go in the prompt as worked examples, before the one being solved. They
# come from the example pool, which never contains a playable answer, so an example can't give the
# answer away. 0 = no examples: the model then has to work out what the task even is, and does much
# worse. More than ~8 mostly costs time.
N_EXAMPLES = 5

# Prefer examples from the puzzle's own category, so the model sees how this kind of clue is answered.
SAME_CATEGORY = True

# How the answers are written in the examples: "title" ("Burt Lancaster"), "upper", "lower".
# Title case is how a model usually sees names and phrases, and the search then holds the answer to
# the same style, which matters a lot: see CASE below.
ANSWER_STYLE = "title"

# Put the board ("Board: ____ _________") in the prompt. The search enforces the board either way;
# showing it lets the model plan ahead, though it counts underscores poorly.
SHOW_BOARD = True

# What the EXAMPLE boards show, so the model has seen a half-revealed board before:
#   "random"  each example at its own point in a game (the first 0-12 letters of E T A O I N ...
#             called). The default: it did best in a head-to-head comparison.
#   "same"    every example shows exactly the letters called on the real board so far
#   "none"    every example board blank
EXAMPLE_REVEAL = "random"

# Add "Called: A E T (not in puzzle: B)" under a board, so the model is told which letters are out
# and not only which are showing.
SHOW_CALLED = True

# =====================================================================================
# 3. THE SEARCH
# =====================================================================================
# Partial answers kept at each board position. More = more candidates found, slower, more memory.
# 16 is the sweet spot on a laptop; 64 finds the truth earlier but was ~4x slower.
BEAMS = 16

# How many next tokens each partial answer tries. None = BEAMS. Raising this is cheap (the model
# only runs on the answers actually kept), and 64 with no first-word cap was the best setting found.
EXPAND = 64

# At most this many beams per position may share a first word, so one likely opening can't spend
# every beam on its endings. None = no cap, which is the better pairing with a generous EXPAND.
MAX_PER_FIRST_WORD = None

# Finished answers to keep from one search.
KEEP = 64

# Run a partial answer through the model only once it is the one being extended, instead of the moment
# it is created (wof/search.py ``_beam_search_lazy``). A pass is then at most BEAMS rows, not every
# answer alive, and nothing is run that gets pruned before its turn. Same answers (same scores up to
# float rounding); False = the first implementation, for comparing against.
LAZY_BEAMS = True

# Extend this many board positions in one pass (needs LAZY_BEAMS). 1 = the exact position-synchronous
# search. More = fewer passes IN PRINCIPLE, but a one-character token always lands on the next
# position, so on real puzzles the passes barely fall while more rows are wasted: left at 1 unless you
# are measuring it. It changes which answers are found, so check the game results.
BEAM_WINDOW = 1

# Drop a partial answer more than this many nats (log-probability) behind the best one at its position.
# None = keep BEAMS at every position regardless. Fewer rows per pass once a few answers dominate; it
# can lose answers the plain search finds. 4 means "e^-4 = 2% as likely as the best". (Needs LAZY_BEAMS.)
BEAM_MARGIN = None

# A second, smaller model that does the beam search while MODEL only scores what it finds: the
# search is ~20 passes one after the other, the scoring is one batched pass. None = off. It must share
# MODEL's tokenizer (same model family, e.g. "Qwen/Qwen2.5-0.5B" for the 1.5B). The probabilities in the
# game are still MODEL's; what changes is which answers it gets to score. Costs the memory of both.
DRAFT_MODEL = "Qwen/Qwen2.5-0.5B"
# How many beams / finished answers the draft keeps. None = BEAMS / KEEP. The draft is cheap, so these
# can be wider than BEAMS and KEEP: scoring finalists is the cheap part of the main model's work.
DRAFT_BEAMS = None
DRAFT_KEEP = None

# Skip the beam search on a turn when last turn's top answer still fits the board and held at least
# this much probability: just re-score last turn's best answers (CARRY of them) and fill. None = always
# search. 0.9 = skip when the solver was 90% sure and nothing has ruled that answer out. Nothing new can be found
# on a skipped turn, so a wrong early favourite can stick: the game results have to say whether that happens.
SKIP_SEARCH_ABOVE = 0.9

# Write answers only in ANSWER_STYLE. Leave this as is. Set to None and, once letters are showing,
# the model copies the board line in capitals ("ZEEPING THE ZAIN THING") because copying is so
# cheap for it — those junk answers then crowd the real ones out of the beams.
CASE = ANSWER_STYLE

# =====================================================================================
# 4. PLAYING A PUZZLE
# =====================================================================================
# Which letter to call:
#   "likely"               most likely to be in the puzzle (the show's play: a miss loses your turn)
#   "money"                most expected occurrences (the wheel pays per occurrence)
#   "info"                 most expected information about the answer
#   "decisive"             the letter that best separates the leading answers (fastest to solve,
#                          since here a miss costs no more than a hit)
#   "likely_then_decisive" the default: "likely" until a few answers hold most of the probability
#                          AND a quarter of the board is showing, then "decisive"
POLICY = "likely_then_decisive"

# "any", "consonant" or "vowel" (falls back to any letter once that kind runs out).
KIND = "any"

# Re-score this many of last turn's best answers that still fit and this turn's search missed, so
# an answer found once isn't lost to a later search's bad luck. 0 = every turn starts from scratch.
CARRY = 10

# Once every other word of the phrase is settled, try every word of a word list in the one open
# board word and score each whole answer. This is what finds "A WISH COME TRUE" when the
# left-to-right search only ever writes "A Fish Come True". False = off (`play.py --no-fill`), which
# is faster but leaves the solver stuck on puzzles of that shape.
FILL_SLOTS = True

# It is the most expensive thing in a turn, because every fill is a whole answer through the model,
# so FILL_MAX_WORDS bounds it — as a GATE, not a cap. A board word with more than this many fitting
# words is left alone until another letter is revealed; one with fewer has all of them tried. (The
# words the search itself wrote into that slot are a second budget of the same size, ranked by how
# well they scored, and tried either way.) So a filled board word costs at most
# 2 x FILL_MAX_WORDS x FILL_CONTEXTS answers, and only one board word is filled per turn.
#
# 300 is chosen from the case this whole pass exists for: "A ____ _O_E _R_E" (A WISH COME TRUE with
# A E L O R called) has 243 fitting words, and filling it finds the answer at 10.3x the best answer
# the search itself wrote. Much below 300 and that slot gets gated out instead.
# Measured on a laptop CPU, batch 32: ~250-450 fills is ~4-6s with the 0.5B model, ~30s with 1.5B.
FILL_MAX_WORDS = 300
# Rest-of-the-phrase variants to fill into (the best answers that differ outside the open word). 1 =
# only the leading phrasing, which is usually the only one that matters; 2 doubles the cost.
FILL_CONTEXTS = 1
# How settled "the rest of the phrase is settled" means: every OTHER board word with a hidden letter
# needs its most likely word to hold this much of the candidates before the open one is filled.
# Raise it to make filling fire later and less often (early on the candidates are mostly junk
# anyway, so a fill there rarely pays for itself); 0 = fill on every turn it can.
FILL_MIN_CONFIDENCE = 0.8
# Fills scored per model pass. Only speed: the scores are the same at any size (up to float rounding).
# Each pass copies the prompt's cache and reads the model's scores back once, so on a GPU (CUDA or a
# Mac's "mps") bigger batches mean fewer of those round trips, at the price of memory for the pass's
# scores (~150k numbers per token per fill). The older default, 32, was picked on a laptop CPU; 64 is
# a guess for a GPU that has not been measured, so time it against 32 with TIMING on before keeping it.
FILL_BATCH = 64

# Solve instead of calling a letter once the solve signal is at or below this (lower = surer).
# Roughly: 0.01 means the top answer is ~89% likely, 0.005 ~95%. None = never guess, just keep
# calling letters until the board is full (useful for watching the whole trajectory).
SOLVE_AT = 0.01

# ... and only if the top answer itself is at least this likely. This is what stops the solver
# guessing an answer the judge doubts, when the letters look certain but the phrase doesn't.
SOLVE_MIN_TOP = 0.9

# What "sure enough" means: "expected_brier" is the solver's own estimate and uses nothing it
# couldn't know. "brier" measures against the true answer, i.e. it peeks: a cheating upper bound.
SOLVE_SIGNAL = "expected_brier"

# Sampling draws per turn, to estimate how much of the model's probability the beams found
# (wof/adjust.py). Each draw costs about one beam, and small numbers are noisy. 0 = beams only.
GAME_SAMPLES = 0

# =====================================================================================
# 5. THE ANSWER JUDGE (optional — everything works without it)
# =====================================================================================
# A small base model can end up confident in nonsense that happens to fit the board ("What You
# Give Me Treats!"), simply because nothing better was found. The judge asks a second model one
# yes/no question per candidate — "is this real, familiar English that fits the category?" — and
# reweights the answers, moving probability to an explicit "none of these" when every candidate is
# junk. The solver then keeps calling letters instead of confidently guessing garbage.
#
# It needs a TypeSafe API key in the TYPESAFE_API_KEY environment variable. With no key, the solver
# plays without it and says so once. See docs/setup.md for how to get one and what it costs.
#
# Off by default, since it needs that key; turn it on once you have one.
USE_JUDGE = False

# Which puzzle categories the judge is asked about. None = every category. A list (or one name)
# restricts it to those categories, matched on the puzzle's category case-insensitively; every other
# puzzle is played as if USE_JUDGE were off, and no judge questions are asked or paid for. The
# wordplay categories are where it earns its keep, because there the model's own probabilities are
# least able to tell a real answer from board-fitting junk: JUDGE_CATEGORIES = ["BEFORE & AFTER"]
# uses it for Before & After puzzles only (their category names are in data/puzzles.json).
JUDGE_CATEGORIES = None

# The judge model, pinned on purpose: "jev-latest" moves with every release, which would quietly
# shift your results.
JUDGE_MODEL = "jev-1.14.0"

# How much the judge counts: P(answer) x judge score ** JUDGE_WEIGHT. 0 = ignore its scores (but
# keep the "none of these" share).
JUDGE_WEIGHT = 1.0

# P(the answer is none of the candidates) before the judge looks, on an empty board. It shrinks as
# letters are revealed. With GAME_SAMPLES > 0, the measured 1 - coverage is used instead.
JUDGE_PRIOR_UNKNOWN = 0.1

# How highly the judge rates a genuinely REAL answer, which is what "none of these" is weighed
# against. None = the judge's own measured rates (wof/judge.py's REAL_RATES). A number overrides it;
# re-measure with wof.judge.calibrate_real_rate after changing the model or a question's wording.
JUDGE_REAL_RATE = None

# =====================================================================================
# 6. TIMING
# =====================================================================================
# Put a stopwatch on every step of every turn (wof/timing.py) and print the report at the end of a
# game: how long a turn took, and where those seconds went — building the prompt, the beam search
# (and inside it, the model's own forward passes against the Python around them), re-scoring the
# answers carried from last turn, the fill-one-word pass, the judge's wait on the network, the
# letter arithmetic, choosing a letter.
#
# The number to beat is the show's: a contestant calls a letter in about 3-5 seconds. Nothing can
# be optimized before it is measured, and "it must be the model" is a guess until the report says
# so. Timing costs about a microsecond per step, i.e. nothing it could distort -- except on a GPU
# (CUDA, or a Mac's "mps"), which runs asynchronously: a model call returns once its work is queued,
# so with no stopwatch help its seconds would be billed to whatever step next reads a number back.
# So with TIMING on, the solver waits for the GPU at the end of each model call and each cache copy
# (`LLMSolver._sync`), which makes every step's time its own. That wait stops the CPU from queueing the next
# step's work while the GPU is busy, so a timed run is a little slower than an untimed one: use it to
# see WHERE the seconds go, and compare total speed with TIMING off.
#
# Off by default: it is for working on speed, not for watching a puzzle being solved. On, every turn
# also says how long it and its slower steps took, and each game ends with the full breakdown.
# `play.py --verbose` turns it on for one run (along with the rest of its detailed output).
TIMING = False

# How many levels of the step tree to print. None = all of them; 2 is the overview (per turn, then
# the big steps); 3 adds what each of those is made of.
TIMING_DEPTH = None

# Leave steps faster than this out of the report. 0 = print every one, however small.
TIMING_MIN_SECONDS = 0.0


# =====================================================================================
# HELPERS — the two scripts build everything through these, so nothing is configured twice
# =====================================================================================

def start_timing(on: bool | None = None):
    """Switch the step stopwatch on or off per ``TIMING`` (``wof.timing``); returns the timer.

    Call it before anything else, so loading the model and reading the puzzles are measured too.
    """
    from wof import timing

    return timing.enable(TIMING if on is None else on)


def puzzles():
    """The bundled puzzle set (``wof.puzzles.Puzzles``): ``.play`` and ``.examples``."""
    from wof.puzzles import load_puzzles

    return load_puzzles(PUZZLES_FILE)


def load_model(quiet: bool = False, verbose: bool = True):
    """The language model, loaded once. Downloads it on the first run (see docs/setup.md).

    Spins while it loads (``wof.term``) and, by default, leaves one line behind saying what was
    loaded, where it runs, and how many of its tokens can end up in an answer. ``verbose=False``
    (``play.py``'s default) trims that to just the model and device, with no line left at all once
    it's done, and hides the libraries' own progress bar and log noise in favor of the one number
    that matters before the wait: the size of the weights being read from disk into memory, in GB
    (the model lives in this process's memory, so it is read again on every run). ``quiet=True``
    is for a caller that prints its own progress instead (overrides ``verbose``).
    """
    from wof import term
    from wof.search import LLMSolver

    if verbose:
        with term.step(f"loading {MODEL} into memory", quiet=quiet) as s:
            solver = LLMSolver(MODEL, device=DEVICE, **_dtype_kw())
            solver.prompt_cache = PROMPT_CACHE
            solver.lazy_beams = LAZY_BEAMS
            s.label = f"{solver.model_name} on {solver.device}" + (f" ({DTYPE})" if DTYPE else "")
            s.ok(f"{len(solver.token_text):,} of its tokens can appear inside an answer, "
                 f"{len(solver.end_ids)} can end one")
        solver.draft = _load_draft(quiet)
        return solver

    size = _downloaded_size_gb(MODEL)
    label = f"loading {MODEL} into memory" + (f"  ({size:.1f} GB of weights)" if size else "")
    with term.spinner(label) if not quiet else nullcontext():
        solver = LLMSolver(MODEL, device=DEVICE, quiet=True, **_dtype_kw())
        solver.prompt_cache = PROMPT_CACHE
        solver.lazy_beams = LAZY_BEAMS
    solver.draft = _load_draft(quiet)
    return solver


def _dtype_kw() -> dict:
    """``dtype=DTYPE`` for ``LLMSolver``, or nothing at all when ``DTYPE`` is ``None`` (its own default)."""
    return {"dtype": DTYPE} if DTYPE else {}


def _load_draft(quiet: bool = False):
    """The draft model (``DRAFT_MODEL``), loaded the same way as the main one, or ``None`` if there isn't one."""
    from wof import term
    from wof.search import LLMSolver

    if not DRAFT_MODEL or DRAFT_MODEL == MODEL:  # a draft that is the main model would only load it twice
        return None
    with term.spinner(f"loading the draft model {DRAFT_MODEL} into memory") if not quiet else nullcontext():
        draft = LLMSolver(DRAFT_MODEL, device=DEVICE, quiet=True, **_dtype_kw())
    draft.prompt_cache = PROMPT_CACHE
    draft.lazy_beams = LAZY_BEAMS
    return draft


def make_judge(quiet: bool = False):
    """The answer judge, or ``None`` if it's switched off or has no API key."""
    from wof import judge as judge_mod

    if not USE_JUDGE:
        return None
    if not os.environ.get(judge_mod.API_KEY_ENV):
        if not quiet:
            print(f"note: USE_JUDGE is on but {judge_mod.API_KEY_ENV} isn't set, so there is no answer judge.\n"
                  f"      Everything still works. Run `python config.py` to type a key in (it saves it\n"
                  f"      to .env for you), or put USE_JUDGE = False in config.py to stop asking.")
        return None
    return judge_mod.JevJudge(JUDGE_MODEL)


def letter_policy():
    """The letter policy named by ``POLICY``."""
    from wof.policy import POLICIES

    if POLICY not in POLICIES:
        raise ValueError(f"POLICY must be one of {sorted(POLICIES)}, got {POLICY!r}")
    return POLICIES[POLICY]


def prompt_examples(puzzle, pool=None, seed: int = 0):
    """The solved puzzles to show the model before ``puzzle`` (``N_EXAMPLES``, ``SAME_CATEGORY``)."""
    from wof.puzzles import pick_examples

    if not N_EXAMPLES:
        return []
    pool = pool if pool is not None else puzzles().examples
    return pick_examples(pool, puzzle, n=N_EXAMPLES, same_category=SAME_CATEGORY, seed=seed)


def fill_vocab(pool):
    """The word list ``FILL_SLOTS`` fills single board words from.

    The example answers' own words first (the words that really do turn up in answers), then
    ``FILL_WORDS_FILE`` for coverage.
    """
    from wof.slots import build_vocab

    return build_vocab(pool, FILL_WORDS_FILE)


def judge_applies(category: str) -> bool:
    """Is the answer judge asked about puzzles of this category? (``JUDGE_CATEGORIES``; ``None`` = all)"""
    if JUDGE_CATEGORIES is None:
        return True
    names = [JUDGE_CATEGORIES] if isinstance(JUDGE_CATEGORIES, str) else JUDGE_CATEGORIES
    return category.strip().upper() in {str(n).strip().upper() for n in names}


def turn_solver(solver, puzzle, examples, *, judge=None, vocab=None, truth: str | None = None):
    """An ``LLMTurnSolver`` wired up from this file: what ``play_letters`` calls each turn.

    ``truth``: the real answer, scored directly each turn so you can see how likely the model
    rates it even when the search misses it. It never changes a call.

    ``judge`` is only used for a puzzle whose category ``JUDGE_CATEGORIES`` allows; for any other
    it is dropped here, so the game is played without one.
    """
    from wof.calling import LLMTurnSolver

    if judge is not None and not judge_applies(puzzle.clue.category):
        judge = None

    fill = None
    if FILL_SLOTS:
        if vocab is None:
            raise ValueError("FILL_SLOTS is on, so turn_solver needs vocab=config.fill_vocab(examples_pool)")
        fill = dict(vocab=vocab, min_confidence=FILL_MIN_CONFIDENCE, max_words=FILL_MAX_WORDS,
                    contexts=FILL_CONTEXTS, keep=8, max_slots=1, refill="changed", batch=FILL_BATCH)
    return LLMTurnSolver(
        solver, puzzle.clue, examples,
        beams=BEAMS, keep=KEEP, max_per_first_word=MAX_PER_FIRST_WORD, expand=EXPAND, case=CASE,
        n_samples=GAME_SAMPLES, style=ANSWER_STYLE, show_board=SHOW_BOARD,
        example_reveal=EXAMPLE_REVEAL, show_called=SHOW_CALLED, carry=CARRY, fill_slots=fill,
        truth=truth, judge=judge, judge_weight=JUDGE_WEIGHT, judge_prior_unknown=JUDGE_PRIOR_UNKNOWN,
        judge_real_rate=JUDGE_REAL_RATE,
        window=BEAM_WINDOW, margin=BEAM_MARGIN, draft_beams=DRAFT_BEAMS, draft_keep=DRAFT_KEEP,
        skip_search_above=SKIP_SEARCH_ABOVE,
    )


def play_kwargs():
    """The ``wof.calling.play_letters`` settings from section 4."""
    return dict(policy=letter_policy(), kind=KIND, solve_at=SOLVE_AT, solve_signal=SOLVE_SIGNAL,
                min_top=SOLVE_MIN_TOP)


# =====================================================================================
# WHAT'S MISSING — the questions `python config.py` asks, so you needn't edit a file
# =====================================================================================
# A setup check that only ever says "MISSING" sends you off to find a file and an editor. These
# turn each gap into one question at the prompt instead: a key to paste, a model to download,
# packages to install, a setting to switch off. The questions themselves (and the spinner the
# checks run under) are `wof/term.py`, so they look the same here as anywhere else in the repo.

def load_env_file(path: Path | None = None) -> list[str]:
    """``NAME=value`` lines from ``.env`` into the environment; returns the names it set.

    Read once, on import, so a key typed in at ``python config.py`` is simply there for every later
    run of ``play.py`` and ``explore.py``. Anything already in the environment wins — an ``export``
    in your shell is the stronger statement and ``.env`` is only the fallback.
    """
    path = ENV_FILE if path is None else path
    if not path.exists():
        return []
    names = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name, value = name.strip(), value.strip().strip('"').strip("'")
        if name and name not in os.environ:
            os.environ[name] = value
            names.append(name)
    return names


def save_env_value(name: str, value: str, path: Path | None = None) -> Path:
    """Write ``NAME=value`` to ``.env``, replacing any line already there for that name.

    The file is created ``0600`` — yours to read, nobody else's — and ``.gitignore`` covers it. A
    secret never goes in ``config.py``: that file is tracked, ``.env`` is not. The value is also set
    in this process, so the run that typed it in can use it immediately.
    """
    path = ENV_FILE if path is None else path
    header = ["# Secrets for the Wheel of Fortune solver, read by config.py on every run.",
              "# Git-ignored on purpose: don't commit it, and don't put these in config.py."]
    lines = path.read_text().splitlines() if path.exists() else header
    for i, line in enumerate(lines):
        if line.split("=", 1)[0].strip() == name:
            lines[i] = f"{name}={value}"
            break
    else:
        lines.append(f"{name}={value}")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.write("\n".join(lines) + "\n")
    os.chmod(path, 0o600)  # in case the file already existed, with wider permissions
    os.environ[name] = value
    return path


def set_setting(name: str, value, path: Path | None = None) -> bool:
    """Rewrite the ``NAME = ...`` line in this file, so an answer at the prompt sticks.

    This is how ``python config.py`` can turn a setting off for you instead of sending you into an
    editor. Plain literals only (``True``/``False``, a number, a string, ``None``), and only a
    setting that already has a line of its own; the comment above it is left exactly as it was.
    ``False`` if the file already said that. Also updates the value for the rest of this run.
    """
    if not isinstance(value, (bool, int, float, str, type(None))):
        raise ValueError(f"set_setting writes plain literals, not {type(value).__name__}")
    path = CONFIG_FILE if path is None else path
    text = path.read_text()
    pattern = re.compile(rf"^{re.escape(name)}[ \t]*=.*$", re.MULTILINE)
    if not pattern.search(text):
        raise LookupError(f"no `{name} = ...` line in {path.name}")
    updated = pattern.sub(lambda _: f"{name} = {value!r}", text, count=1)
    if updated == text:
        return False
    path.write_text(updated)
    globals()[name] = value
    return True


@dataclass
class Gap:
    """Something the solver wants that isn't there, and the one question that fixes it.

    ``fix`` asks and then does it, returning whether it worked (``None`` = nothing to offer).
    ``manually`` is the same thing done by hand, for a run with no terminal to ask in.
    """

    name: str
    what: str
    fix: Callable[[], bool] | None = None
    manually: str = ""


def _hf_home() -> Path:
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))


def _cached_model(model: str = "") -> Path | None:
    """Where Hugging Face has already put this model's weights, if it has."""
    found = sorted(_hf_home().glob(f"**/models--{(model or MODEL).replace('/', '--')}"))
    return found[0] if found else None


def _size_hint(model: str = "") -> str:
    """``~3 GB`` from a name like ``Qwen/Qwen2.5-1.5B``: roughly two bytes a parameter."""
    found = re.search(r"(\d+(?:\.\d+)?)[bB]\b", (model or MODEL).split("/")[-1])
    return f"~{2 * float(found.group(1)):.0f} GB" if found else "~1-15 GB"


def _downloaded_size_gb(model: str = "") -> float | None:
    """How many GB of weight files are already on disk for this model, or ``None`` if it isn't."""
    cached = _cached_model(model)
    if cached is None:
        return None
    snapshots = sorted(cached.glob("snapshots/*"))
    if not snapshots:
        return None
    total = sum(f.stat().st_size for f in snapshots[-1].rglob("*")
               if f.is_file() and f.suffix in (".safetensors", ".bin"))
    return total / 1e9 if total else None


def install_packages() -> bool:
    """Offer to run ``pip install -r requirements.txt`` here, with pip's own output."""
    import importlib
    import importlib.util
    import subprocess

    from wof import term

    print("    torch is the bulk of it. On Linux with no GPU, install the CPU-only build first:\n"
          "      pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
          "    (docs/setup.md). On an NVIDIA card or a Mac, the default build is the right one.")
    if not term.ask_yes_no("Run `pip install -r requirements.txt` now?"):
        return False
    print()
    code = subprocess.call([sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS)])
    importlib.invalidate_caches()
    if code != 0:
        print(f"    pip exited {code}, so nothing here changed. See docs/setup.md.")
        return False
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))


def download_model() -> bool:
    """Offer to fetch the weights now rather than in the middle of the first puzzle."""
    from wof import term

    if not term.ask_yes_no(f"Download {MODEL} now ({_size_hint()})?"):
        return False
    print(f"\n    into {_hf_home()} — Hugging Face prints its own progress below.\n")
    try:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:  # old transformers, or hub not installed: load it the long way instead
            snapshot_download = None
        if snapshot_download is not None:
            snapshot_download(MODEL)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            AutoTokenizer.from_pretrained(MODEL)
            AutoModelForCausalLM.from_pretrained(MODEL)
    except Exception as e:
        print(f"    that failed: {type(e).__name__}: {e}\n"
              f"    docs/setup.md covers proxies, offline machines and running out of disk.")
        return False
    with term.step("model", width=LABEL) as s:
        s.ok(MODEL, "downloaded" if _cached_model() else "fetched, but not where this expected it")
    return _cached_model() is not None


def enter_api_key() -> bool:
    """Ask for a TypeSafe API key, save it to ``.env``, and offer to check it against the API.

    The judge is the one feature that needs a secret, and a secret is the one thing that can't live
    in ``config.py``, because that file is tracked by git. So it goes in ``.env`` instead, which
    ``load_env_file`` reads on every run — nothing to export, nothing to edit.
    """
    from wof import judge as judge_mod
    from wof import term

    env = judge_mod.API_KEY_ENV
    print("    The judge asks a second model whether each candidate is real English, which is what\n"
          "    stops the solver confidently guessing board-fitting junk. It needs a key from\n"
          "    https://typesafe.ai — docs/setup.md says what it costs. Everything works without it.")
    if not term.ask_yes_no("Enter a TypeSafe API key now?"):
        if term.ask_yes_no("Turn the judge off in config.py instead, so this stops asking?"):
            try:
                set_setting("USE_JUDGE", False)
            except (LookupError, OSError) as e:  # a read-only checkout, or an edited-away line
                print(f"    couldn't edit {CONFIG_FILE.name} ({e}); set USE_JUDGE = False yourself.")
            else:
                print(f"    {term.mark('ok')} USE_JUDGE = False in {CONFIG_FILE.name}. "
                      f"Set it back to True whenever you get a key.")
        return False
    key = _clean_key(term.ask_secret(f"paste the key for {env} (not echoed, Enter to cancel): "))
    if not key:
        print("    nothing entered, so nothing was saved.")
        return False
    if problem := _key_problem(key):
        print(f"    that doesn't look like a key ({problem}), so nothing was saved.")
        return False
    saved = save_env_value(env, key)
    print(f"    {term.mark('ok')} saved to {saved.name} (git-ignored, readable only by you) and "
          f"set for this run.\n"
          f"      config.py, play.py and explore.py all read it from there from now on; an\n"
          f"      `export {env}=...` in your shell still takes precedence if you prefer that.")
    if term.ask_yes_no("Check it against the API now (one question, a fraction of a cent)?", default=True):
        return _check_key()
    print(f"  {term.mark('ok')} {'answer judge':<{LABEL}}  on   {env} from {saved.name}")
    return True


def _clean_key(text: str) -> str:
    """What people actually paste: the key, or ``TYPESAFE_API_KEY=key``, or either in quotes."""
    key = text.strip().strip('"').strip("'").strip()
    if "=" in key and key.split("=", 1)[0].strip().isupper():
        key = key.split("=", 1)[1].strip().strip('"').strip("'")
    return key.strip()


def _key_problem(key: str) -> str:
    """Why this can't be an API key, or ``""`` if it might be one."""
    if any(c.isspace() for c in key):
        return "it has whitespace in it"
    if len(key) < 8:
        return "it's too short"
    return ""


def _check_key() -> bool:
    """One real question to the API, so a mistyped key shows up now and not mid-game."""
    from wof import judge as judge_mod
    from wof import term
    from wof.puzzles import Clue

    with term.step("checking the key", width=LABEL, show_seconds=0.0) as s:
        try:
            scores = judge_mod.JevJudge(JUDGE_MODEL, cache_path=None, max_retries=1).judge(
                ["SMALL TALK"], Clue("PHRASE"))
            s.label = "answer judge"  # renamed only now, so the wait itself says what it's doing
            s.ok("on", f'it rates "Small Talk" {next(iter(scores.values())):.0%} real English')
            return True
        except Exception as e:
            s.label = "answer judge"
            s.fail("key refused", f"{type(e).__name__}: {e}")
            print(f"    the key is in {ENV_FILE.name} all the same: replace it there, or run this again.")
            return False


# =====================================================================================
# python config.py — check the setup, fill in what's missing, print every setting
# =====================================================================================
# The settings, grouped by what they actually do rather than by where they sit in this file: the
# word search's knobs together, the fill pass's together, the judge's together. `settings()` is
# that grouping, and the only list of setting names in the repo — a new setting added above belongs
# in one of these groups (tests/test_config.py checks that none is left out).

LABEL = 22  # the label column, so the setup lines and their marks line up

SETTING_GROUPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("the model", "which language model, where it runs, what it keeps between calls",
     ("MODEL", "DEVICE", "DTYPE", "PROMPT_CACHE")),
    ("the puzzles and the prompt", "what the model reads before this board",
     ("PUZZLES_FILE", "N_EXAMPLES", "SAME_CATEGORY", "ANSWER_STYLE", "SHOW_BOARD",
      "EXAMPLE_REVEAL", "SHOW_CALLED")),
    ("the word search", "how widely it hunts for whole answers that fit the board",
     ("BEAMS", "EXPAND", "MAX_PER_FIRST_WORD", "KEEP", "CASE", "LAZY_BEAMS", "BEAM_WINDOW", "BEAM_MARGIN",
      "DRAFT_MODEL", "DRAFT_BEAMS", "DRAFT_KEEP", "SKIP_SEARCH_ABOVE")),
    ("filling one word", "trying a word list in the last open board word (wof/slots.py)",
     ("FILL_SLOTS", "FILL_WORDS_FILE", "FILL_MAX_WORDS", "FILL_CONTEXTS", "FILL_MIN_CONFIDENCE", "FILL_BATCH")),
    ("calling a letter", "which letter each turn, and what carries over to the next one",
     ("POLICY", "KIND", "CARRY", "GAME_SAMPLES")),
    ("solving", "how sure it has to be before it guesses the whole answer",
     ("SOLVE_AT", "SOLVE_MIN_TOP", "SOLVE_SIGNAL")),
    ("the answer judge", "a second model's opinion: real English, or board-fitting junk?",
     ("USE_JUDGE", "JUDGE_CATEGORIES", "JUDGE_MODEL", "JUDGE_WEIGHT", "JUDGE_PRIOR_UNKNOWN", "JUDGE_REAL_RATE")),
    ("timing", "the step stopwatch, and the report at the end of a game",
     ("TIMING", "TIMING_DEPTH", "TIMING_MIN_SECONDS")),
)


def override(item: str) -> None:
    """Set one setting for this run from ``"NAME=VALUE"`` (``play.py --set``): the value is a Python
    literal (``4``, ``None``, ``0.9``, ``"float16"``), or a bare word, which is taken as a string."""
    import ast

    name, sep, text = item.partition("=")
    name = name.strip().upper()
    known = {n for _, _, names in SETTING_GROUPS for n in names}
    if not sep or name not in known:
        raise ValueError(f"--set wants NAME=VALUE with NAME one of the settings in `python config.py`, got {item!r}")
    try:
        value = ast.literal_eval(text.strip())
    except (ValueError, SyntaxError):
        value = text.strip()
    globals()[name] = value


def settings() -> dict[str, object]:
    """Every setting's current value, in the order ``SETTING_GROUPS`` prints them."""
    return {name: globals()[name] for _, _, names in SETTING_GROUPS for name in names}


def check_setup() -> list[Gap]:
    """One line per thing the solver needs, each spinning while it's worked out.

    Returns the gaps: what's missing, and what could be done about it (``offer_fixes``).
    """
    import importlib.util

    from wof import judge as judge_mod
    from wof import term

    gaps: list[Gap] = []
    have = {m: importlib.util.find_spec(m) is not None for m in ("torch", "transformers")}

    with term.step("python", width=LABEL) as s:
        v = sys.version_info
        (s.ok if v >= (3, 10) else s.fail)(f"{v.major}.{v.minor}.{v.micro}", "3.10+ needed")

    with term.step("torch / transformers", width=LABEL) as s:
        if all(have.values()):
            import torch  # the slow import this whole spinner exists for

            where = ("cuda (GPU)" if torch.cuda.is_available()
                     else "mps (Apple Silicon)" if torch.backends.mps.is_available() else "cpu")
            s.ok("installed", f"will run on: {DEVICE or where}")
        else:
            absent = [m for m, ok in have.items() if not ok]
            missing = " and ".join(absent)
            s.fail("MISSING", f"no {missing}")
            gaps.append(Gap("packages", f"{missing} {'are' if len(absent) > 1 else 'is'} not "
                                        f"installed, so nothing can run the model.",
                            install_packages, "pip install -r requirements.txt"))

    with term.step("model", width=LABEL) as s:
        if _cached_model():
            s.ok(MODEL, "already downloaded")
        else:
            s.warn(MODEL, f"not downloaded ({_size_hint()} on first use)")
            gaps.append(Gap("model", f"{MODEL} isn't downloaded: the first run stops and fetches "
                                     f"it ({_size_hint()}), which is fine if you don't mind waiting.",
                            download_model if all(have.values()) else None))

    if DRAFT_MODEL and DRAFT_MODEL != MODEL:  # not a gap: it is simply fetched the first time it is loaded
        with term.step("draft model", width=LABEL) as s:
            if _cached_model(DRAFT_MODEL):
                s.ok(DRAFT_MODEL, "already downloaded")
            else:
                s.warn(DRAFT_MODEL, f"not downloaded ({_size_hint(DRAFT_MODEL)}); fetched automatically on first use")

    with term.step("answer judge", width=LABEL) as s:
        env = judge_mod.API_KEY_ENV
        if not USE_JUDGE:
            s.skip("off", "USE_JUDGE = False in config.py")
        elif os.environ.get(env):
            s.ok("on", f"{env} set" + (f" (from {ENV_FILE.name})" if env in ENV_LOADED else ""))
        else:
            s.warn("off", f"no {env} set (optional; see docs/setup.md)")
            gaps.append(Gap("judge_key", f"USE_JUDGE is on but there's no {env}, so the solver plays "
                                         f"without the judge.",
                            enter_api_key, f"export {env}=..."))

    with term.step("puzzles", width=LABEL) as s:
        try:
            ps = puzzles()
            s.ok(f"{len(ps.play)} to play, {len(ps.examples)} as prompt examples",
                 f"{len(ps.categories())} categories")
        except Exception as e:  # a broken or missing puzzle file should say so here, not mid-game
            s.fail("FAILED", str(e))
            gaps.append(Gap("puzzles", f"the puzzle file didn't load: {e}", None,
                            "check PUZZLES_FILE, or restore data/puzzles.json"))
    return gaps


def offer_fixes(gaps: list[Gap], ask: bool | None = None) -> None:
    """Say what's missing and, when there's someone to ask, offer to fix each one right here.

    ``ask``: ``None`` = only in a terminal (``wof.term.interactive``). With nobody to answer — a
    redirected run, CI, a notebook — it just prints the gap and the command that fixes it.
    """
    from wof import term

    if not gaps:
        return
    ask = term.interactive() if ask is None else ask
    term.rule("WHAT'S MISSING")
    for gap in gaps:
        print(f"\n  {term.mark('warn')} {gap.what}")
        fixed = bool(ask and gap.fix is not None and gap.fix())
        if not fixed and gap.manually:
            print(f"    by hand:  {gap.manually}")
    if not ask and any(gap.fix for gap in gaps):
        print("\n  `python config.py` in a terminal offers to do these for you.")
    print()


def print_settings() -> None:
    """Every setting, in functional groups (``SETTING_GROUPS``)."""
    from wof import term

    term.rule("SETTINGS")
    for title, what, names in SETTING_GROUPS:
        print(f"\n  {title}  —  {what}")
        for name in names:
            value = globals()[name]
            print(f"    {name:<{LABEL}} " + (str(value) if isinstance(value, Path) else repr(value)))


def status(fix: bool | None = None) -> None:
    """``python config.py``: check the setup, offer to fill in the gaps, print every setting.

    ``fix``: ask the questions (default: only when there's a terminal to ask in).
    """
    from wof import term

    term.rule("SETUP")
    offer_fixes(check_setup(), ask=fix)
    print_settings()
    print(f"\nedit {CONFIG_FILE.name} to change any of these, then:  python play.py   "
          f"(or open explore.py)\n")


# A key typed in once is in the environment for every later run, so this is read on import.
ENV_LOADED = load_env_file()

if __name__ == "__main__":
    status()
