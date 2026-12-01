"""Candidate answers from an open-weight LLM, searched token by token under the board's constraint.

How it works (``explore.py`` walks through each step with real output):

1. **Prompt.** A few solved puzzles as examples, then the target's category / hint / year /
   category context (and, by default, its board), ending in ``Answer:``.
2. **Which tokens fit the board.** The answer the model writes is ``" " + board`` long. For every
   character position we precompute which vocabulary tokens could start there: a hidden ``_``
   takes any *uncalled* letter (either case), a revealed letter takes itself (either case),
   punctuation and spaces must match exactly, and nothing may run past the end. The model may
   write ``Burt Lancaster`` or ``BURT LANCASTER``; both fit ``____ _________`` and count as the
   same answer. (Normal case matters: Qwen spells " Burt Lancaster" in 3 tokens it knows well and
   " BURT LANCASTER" in 5 awkward ones.)
3. **Search.** At each step the model gives a probability for every one of its ~150k tokens. We
   keep the model's own (unrenormalized) log-probability of each token and simply skip tokens
   that don't fit. Once an answer fills the board, it must end: we add log P(newline), the
   model's probability that the answer stops there.
   - ``beam_search``: keep the ``beams`` highest-probability partial answers at every step.
     Gives the model's top guesses; their probabilities, renormalized, are the posterior.
   - ``sample``: draw answers at random from the board-fitting tokens and reweight each by
     (model probability) / (probability of drawing it). Noisier, but estimates the whole
     distribution rather than just its top, and also estimates the total probability mass the
     model puts on board-fitting answers, which says how much of it the beams covered.
4. ``AnswerPosterior`` turns the scored answers into letter probabilities (``wof/posterior.py``).
5. ``fill_slots`` is a last pass for the answer the left-to-right search can't reach: once every
   other word of the phrase is settled, try every word of a word list in the one open word and
   score each whole answer.

Because the score is always the model's full log P(answer | prompt), no rescoring is needed:
the probability of a finished answer is the product of its tokens' probabilities (plus the stop).
Renormalizing over board-fitting answers is Bayes' rule, P(answer | clue, board).

One approximation: a string can be written as different token sequences (" Bu"+"rt" vs
" B"+"urt"). Beam search finds whichever paths it finds and sums duplicates; it does not
enumerate every spelling, so probabilities are slightly understated (usually negligibly).
"""

from __future__ import annotations

import copy
import math
import re
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field

import random

from . import timing
from .board import BOARD_PUNCTUATION, FREQUENCY_ORDER, HIDDEN, LETTERS, Board, normalize
from .posterior import AnswerPosterior, Candidate
from .puzzles import Clue, Puzzle

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B"  # base (not instruct) model; "Qwen/Qwen2.5-0.5B" is ~3x faster, a bit dumber

PROMPT_HEADER = (
    "Wheel of Fortune puzzles. Each one lists its category, any hint, the year it aired and the "
    "board (each _ is a hidden letter), then the solution."
)
# Characters a token may contain inside an answer: letters (either case) and board punctuation.
ANSWER_CHARS = set(LETTERS) | set(LETTERS.lower()) | set(BOARD_PUNCTUATION)


# --- text helpers --------------------------------------------------------------------------------

def title_case(answer: str) -> str:
    """ "THE WAY TO A MAN'S HEART" -> "The Way To A Man's Heart" (hyphen parts capitalized too)."""
    def word(w: str) -> str:
        return "-".join(part[:1].upper() + part[1:].lower() for part in w.split("-"))
    return " ".join(word(w) for w in answer.split(" "))


def styled(answer: str, style: str) -> str:
    """How an answer is written in the prompt's examples: 'title' (default), 'upper' or 'lower'."""
    answer = normalize(answer)
    return {"title": title_case, "upper": str.upper, "lower": str.lower}[style](answer)


def show_token(s: str) -> str:
    """A token made readable: leading/trailing spaces as '␣', newlines as '⏎'."""
    return "[" + s.replace(" ", "␣").replace("\n", "⏎") + "]"


CASES = (None, "title", "upper", "lower")


def letter_cases(template: str, case: str | None) -> list[str | None]:
    """For each position of ``template``, the case a letter there must be written in.

    ``None`` = either case (the default: the model may write "Burt Lancaster" or "BURT LANCASTER").
    "title" / "upper" / "lower" lock it to that style, exactly as ``styled()`` writes the examples:
    in title case a letter is uppercase when it starts a word or a hyphen-separated part
    ("Man's", "Jack-In-The-Box"), lowercase otherwise. Non-letter positions get ``None``.

    Why lock it: once letters are revealed, the prompt's board line ("_EEPING THE _AIN THING")
    is nearly the answer in capitals, and copying it is so cheap for the model that all-caps
    answers with arbitrary letters in the blanks ("ZEEPING THE ZAIN THING") crowd the beams out.
    Locked to the examples' title case, copying the board is impossible and every beam is spent
    on answers written the way the model writes real phrases.
    """
    if case not in CASES:
        raise ValueError(f"case must be one of {CASES}, got {case!r}")
    out: list[str | None] = []
    for i, t in enumerate(template):
        if t != HIDDEN and t not in LETTERS:
            out.append(None)
        elif case is None:
            out.append(None)
        elif case == "upper":
            out.append("U")
        elif case == "lower":
            out.append("L")
        else:  # title: first character of a word or of a hyphen-separated part
            out.append("U" if i == 0 or template[i - 1] in " -" else "L")
    return out


def _char_class(t: str, allowed: str, want: str | None = None) -> str:
    """Regex for what can sit at a board position: hidden -> uncalled letters, else itself.

    ``want``: "U" / "L" restricts a letter to that case; ``None`` allows either.
    """
    if t == HIDDEN:
        if not allowed:
            return "(?!)"
        return {"U": f"[{allowed}]", "L": f"[{allowed.lower()}]"}.get(want, f"[{allowed}{allowed.lower()}]")
    if t in LETTERS:
        return {"U": t, "L": t.lower()}.get(want, f"[{t}{t.lower()}]")
    return re.escape(t)


def token_fits(template: str, allowed: frozenset[str] | str, pos: int, s: str,
               case: str | None = None) -> bool:
    """Can token text ``s`` be written starting at ``template[pos]``? (letters in ``case``, see letter_cases)"""
    if pos + len(s) > len(template):
        return False
    cases = letter_cases(template, case)
    for i, (t, c) in enumerate(zip(template[pos:], s), start=pos):
        if t == HIDDEN:
            if c.upper() not in allowed or c.upper() not in LETTERS:
                return False
        elif t in LETTERS:
            if c.upper() != t:
                return False
        elif c != t:
            return False
        if cases[i] == "U" and c != c.upper() or cases[i] == "L" and c != c.lower():
            return False
    return True


def prefix_ok(template: str, allowed: frozenset[str] | str, text: str, case: str | None = None) -> bool:
    """Can ``text`` be the start of an answer to ``template``?"""
    return token_fits(template, allowed, 0, text, case)


REVEAL_MODES = ("none", "same", "random")


def example_reveals(examples: list[Puzzle], board: Board | None, mode: str = "none",
                    seed: int = 0, max_called: int = 12) -> list[frozenset[str]]:
    """Which letters each example's board shows as called (every occurrence revealed).

    - ``"none"``: every example board is blank, as on an empty board.
    - ``"same"``: the letters called so far on the target ``board``, so each example looks like
      the target does right now ("these letters are showing; write the whole answer").
    - ``"random"``: each example gets its own point in a game: the first 0..``max_called`` letters
      in English-frequency order (E, T, A, O, I, N, ...), roughly what a contestant calls, so some
      land and some miss. Seeded by ``seed`` and the example, so a prompt is reproducible.

    Why: with blank example boards the model never sees a half-revealed board next to its answer,
    so it has to work out on its own what "_EEPING THE _AIN THING" asks for.
    """
    if mode not in REVEAL_MODES:
        raise ValueError(f"mode must be one of {REVEAL_MODES}, got {mode!r}")
    if mode == "none":
        return [frozenset()] * len(examples)
    if mode == "same":
        called = board.called if board is not None else frozenset()
        return [called] * len(examples)
    out = []
    for ex in examples:
        rng = random.Random(f"{seed}|{ex.answer}")
        out.append(frozenset(FREQUENCY_ORDER[:rng.randint(0, max_called)]))
    return out


def called_line(board: Board) -> str:
    """ "Called: A E T (not in puzzle: B)" for a board with letters called, "" otherwise."""
    if not board.called:
        return ""
    missed = sorted(board.absent)
    return f"Called: {' '.join(sorted(board.called))}" + (f" (not in puzzle: {' '.join(missed)})" if missed else "")


def prompt_parts(clue: Clue, board: Board | None = None, examples: list[Puzzle] = (),
                 style: str = "title", show_board: bool = True,
                 example_called: list[frozenset[str]] | None = None,
                 show_called: bool = False) -> tuple[str, str]:
    """``build_prompt``'s text in two parts: (the header and worked examples, this puzzle's block).

    They concatenate to the prompt exactly, and the split is where it is for a reason: as a game
    goes on only the second part changes (the board line and "Called:"), while the first is the
    same text every turn. So the first part can be put through the model once and its KV cache
    extended each turn, instead of the whole prompt being re-run every time
    (``LLMSolver.warm_prompt``). The exception is ``example_reveals(mode="same")``, which rewrites
    the examples' boards every turn too.

    The arguments are ``build_prompt``'s, which documents them.
    """
    def block(c: Clue, b: Board | None, answer: str | None) -> list[str]:
        lines = [f"Category: {c.category}"]
        if c.hint:
            lines.append(f"Hint: {c.hint}")
        if c.year:
            lines.append(f"Year: {c.year}")
        if c.context:
            lines.append(f"Context: {c.context}")
        if show_board and b is not None:
            lines.append(f"Board: {b.template}")
            if show_called and called_line(b):
                lines.append(called_line(b))
        lines.append("Answer:" + (f" {styled(answer, style)}" if answer is not None else ""))
        return lines

    example_called = example_called or [frozenset()] * len(examples)
    if len(example_called) != len(examples):
        raise ValueError("example_called needs one set of letters per example")
    lines = [PROMPT_HEADER, ""]
    for ex, called in zip(examples, example_called):
        lines += block(ex.clue, ex.board(set(called)), ex.answer) + [""]
    # "\n".join(a + b) == "\n".join(a) + "\n" + "\n".join(b),
    # so these two parts really do concatenate to exactly the prompt
    return "\n".join(lines) + "\n", "\n".join(block(clue, board, None))


def build_prompt(clue: Clue, board: Board | None = None, examples: list[Puzzle] = (),
                 style: str = "title", show_board: bool = True,
                 example_called: list[frozenset[str]] | None = None, show_called: bool = False) -> str:
    """The text the model continues. Ends in "Answer:"; the model writes " <answer>\\n".

    ``show_board``: include the board ("Board: ____ _________") for the examples and the target.
    The board constraint is enforced during the search either way; showing it lets the model plan
    ahead (it knows the next word must be 9 letters before it starts it). Note that the model is
    weak at counting underscores, so this helps less than you'd hope.

    ``example_called``: for each example, the letters its board shows as called (see
    ``example_reveals``); default none, i.e. blank example boards.
    ``show_called``: add a "Called: A E T (not in puzzle: B)" line under any board with letters
    called, so the model is told which letters are out, not only which are showing.

    ``prompt_parts`` is the same text, split into the part that stays the same all game and
    the part that changes, which is what lets a turn reuse the prompt's KV cache.
    """
    return "".join(prompt_parts(clue, board, examples, style=style, show_board=show_board,
                                example_called=example_called, show_called=show_called))


# --- results -------------------------------------------------------------------------------------

@dataclass
class TokenStep:
    text: str          # the token's characters
    logprob: float     # the model's log P(this token | everything before), NOT renormalized
    fit_logmass: float  # log of the total probability of all tokens that fit the board at this step

    @property
    def prob(self) -> float:
        return math.exp(self.logprob)


@dataclass
class Path:
    """One answer the search produced, with how the model got there token by token."""

    text: str                     # as the model wrote it, e.g. "Burt Lancaster"
    steps: list[TokenStep]
    end_logprob: float = 0.0      # log P(the answer stops here: a newline next)
    q_logprob: float = 0.0        # sampling only: log P(the sampler drew exactly this path)

    @property
    def answer(self) -> str:
        return normalize(self.text)

    @property
    def logprob(self) -> float:
        """log P(answer | prompt) along this path: every token plus the stop."""
        return sum(s.logprob for s in self.steps) + self.end_logprob

    @property
    def log_weight(self) -> float:
        """Sampling only: log [ P(path) / P(drawing it) ], its importance weight."""
        return self.logprob - self.q_logprob


@dataclass
class TokenTable:
    """The model's next-token prediction at one point: its top tokens and which of them fit."""

    prefix: str
    rows: list[tuple[str, float, bool]]  # (token text, P, fits the board)
    fit_mass: float                      # total P of every token that fits the board
    top_fitting: list[tuple[str, float]]  # the most likely tokens among those that fit
    ends_here: bool = False              # the prefix already fills the board: only a newline fits


@dataclass
class SearchResult:
    method: str
    prompt: str
    board: Board
    paths: list[Path]
    trace: list[dict] = field(default_factory=list)  # beam search: the beams at each step
    n_draws: int = 0  # sampling only: draws attempted, incl. dead ends that produced no answer (weight 0)
    # beam search: for each word of the board (by index), every word the search wrote there -> the best
    # log P of a partial answer that had just written it. ``LLMSolver.fill_slots`` draws on these.
    words: list[dict[str, float]] = field(default_factory=list)

    def answer_logweights(self) -> dict[str, float]:
        """Each distinct answer's log-weight, spellings/tokenizations of the same answer summed.

        beam:   log P(answer | prompt)
        sample: log of the summed importance weights of every draw of that answer
        """
        out: dict[str, list[float]] = defaultdict(list)
        for p in self.paths:
            out[p.answer].append(p.logprob if self.method == "beam" else p.log_weight)
        return {a: _logsumexp(v) for a, v in out.items()}

    def posterior(self) -> AnswerPosterior:
        return AnswerPosterior(self.board, [Candidate(a, w, f"llm-{self.method}")
                                            for a, w in self.answer_logweights().items()])

    def fit_mass_estimate(self) -> float:
        """Sampling only: estimated total P(model writes SOME board-fitting answer | prompt)."""
        if not self.paths:
            return 0.0
        n = self.n_draws or len(self.paths)
        return math.exp(_logsumexp([p.log_weight for p in self.paths]) - math.log(n))

    def effective_sample_size(self) -> float:
        """Sampling only: how many equally-weighted draws the weighted draws are worth."""
        lw = [p.log_weight for p in self.paths]
        if not lw:
            return 0.0
        return math.exp(2 * _logsumexp(lw) - _logsumexp([2 * x for x in lw]))


@dataclass
class FillResult:
    """What ``LLMSolver.fill_slots`` added, and per open board word what it tried.

    ``slots``: one dict per board word filled: ``word`` (index), ``pattern`` (as shown on the
    board), ``confidence`` (the weakest other hidden word's top share), ``locked`` ((index, word,
    share) for every other hidden word), ``contexts`` (the answers whose other words were used),
    ``tried`` (new answers scored), ``best`` ((answer, log P) of the best fill, kept or not) and
    ``added`` (the fills that made it into ``paths``). ``top_logprob``: the search's best answer
    before filling, to compare against. ``done``: a key per (board word, its pattern, context)
    filled this time, to pass back as ``skip`` on the next turn. ``skipped``: open board words left
    alone this time, each ``{"word", "pattern", "reason"}`` with reason ``"unchanged"`` (filled
    the same way on an earlier turn) or ``"max_slots"`` (this turn's quota was used up).
    """

    paths: list[Path]
    slots: list[dict]
    top_logprob: float = float("nan")
    done: set = field(default_factory=set)
    skipped: list = field(default_factory=list)


def board_word(board: Board, i: int) -> str:
    """Board word ``i`` as shown (``"_O_E"``)."""
    return board.template.split(" ")[i]


def first_word(text: str) -> str:
    """The first word of an answer-so-far, case-folded ("" before any letter): " Kfc Man" -> "KFC"."""
    words = text.split()
    return normalize(words[0]) if words else ""


def open_word(text: str, template: str) -> str | None:
    """The first word of ``text`` that the board doesn't already give away, case-folded.

    ``template`` is the board as the model writes it (``" " + board.template``), aligned with
    ``text`` character by character. A word whose letters are all revealed (or a word of only
    punctuation) is the same in every answer, so it can't tell answers apart; this skips those and
    returns the first word with a hidden slot, as far as ``text`` has written it. ``None`` if
    ``text`` hasn't reached such a word yet. On an empty board this is just ``first_word``.
    """
    start = 0
    for word in template.split(" "):
        end = start + len(word)
        if HIDDEN in word:
            if len(text) <= start:
                return None
            return normalize(text[start:end])
        start = end + 1
    return None


def _logsumexp(xs: list[float]) -> float:
    if not xs:
        return -math.inf
    m = max(xs)
    if m == -math.inf:
        return m
    return m + math.log(sum(math.exp(x - m) for x in xs))


def word_spans(template: str) -> list[tuple[int, int]]:
    """Each board word's (start, end) in ``template`` = ``" " + board.template`` (the answer as written)."""
    spans, start = [], 1
    for word in template[1:].split(" "):
        spans.append((start, start + len(word)))
        start += len(word) + 1
    return spans


def word_index(spans: list[tuple[int, int]], reach: int) -> int:
    """Which word (of ``word_spans``) a text ``reach`` characters long is in (a space counts with the next word)."""
    for i, (_, end) in enumerate(spans):
        if reach <= end:
            return i
    return len(spans) - 1


class _WordBank:
    """Every word a search writes in each board word, with the best partial-answer log P that wrote it."""

    def __init__(self, template: str):
        self.spans = word_spans(template)
        self.words: list[dict[str, float]] = [{} for _ in self.spans]

    def add(self, text: str, n_before: int, score: float) -> None:
        """``text`` just grew from ``n_before`` characters: record any word it completed."""
        for i, (start, end) in enumerate(self.spans):
            if n_before < end <= len(text):
                w = text[start:end]
                if score > self.words[i].get(w, -math.inf):
                    self.words[i][w] = score


# --- one shared copy of the prompt in the search's KV cache ----------------------------------------

_SHARED_PREFIX_LAYER = None


def _shared_prefix_layer_class():
    """A ``transformers`` cache layer that keeps the prompt once and only the answer tokens per row.

    The search keeps hundreds of partial answers alive at once, and an ordinary cache stores the
    whole prompt again for every one of them: with Qwen2.5-1.5B (~57 KB per token in float32) and a
    ~600-token prompt that's ~34 MB per row, ~10 GB at 64 beams (~300 rows), twice that while rows
    are reordered. This layer stores the prompt's keys/values once (``[1, heads, prompt, dim]``)
    and per row only what the answer added. When a layer runs, it joins the shared prompt
    (broadcast, not copied) to each row's answer part and hands that to attention; the joined copy
    exists for one layer at a time and is freed straight after. Same numbers as the plain cache.
    """
    global _SHARED_PREFIX_LAYER
    if _SHARED_PREFIX_LAYER is None:
        import torch
        from transformers.cache_utils import DynamicLayer

        class SharedPrefixLayer(DynamicLayer):
            def __init__(self, prefix_keys, prefix_values):
                super().__init__()
                self.prefix_keys, self.prefix_values = prefix_keys, prefix_values
                # The rows' own part starts empty but 4-D, so reordering rows (index_select on dim 0)
                # works before anything has been added to it.
                self.keys, self.values = prefix_keys[:, :, :0], prefix_values[:, :, :0]
                self.device = prefix_keys.device
                self.is_initialized = True

            def update(self, key_states, value_states, *args, **kwargs):
                self.keys = torch.cat([self.keys, key_states], dim=-2)
                self.values = torch.cat([self.values, value_states], dim=-2)
                rows = self.keys.shape[0]
                return (torch.cat([self.prefix_keys.expand(rows, -1, -1, -1), self.keys], dim=-2),
                        torch.cat([self.prefix_values.expand(rows, -1, -1, -1), self.values], dim=-2))

            def get_seq_length(self) -> int:
                return self.prefix_keys.shape[-2] + self.keys.shape[-2]

        _SHARED_PREFIX_LAYER = SharedPrefixLayer
    return _SHARED_PREFIX_LAYER


def share_prompt_cache(cache) -> bool:
    """Turn a prompt's KV cache into one whose rows share a single copy of the prompt, in place.

    Returns ``False`` (and changes nothing) if this ``transformers`` version's cache isn't the
    per-layer ``DynamicLayer`` kind, so the caller keeps the plain cache: same results, more memory.
    """
    layers = getattr(cache, "layers", None)
    if not layers:
        return False
    try:
        from transformers.cache_utils import DynamicLayer
        cls = _shared_prefix_layer_class()
    except ImportError:
        return False
    if not all(type(layer) is DynamicLayer and layer.keys is not None and layer.keys.dim() == 4
               for layer in layers):
        return False
    for i, layer in enumerate(layers):
        layers[i] = cls(layer.keys, layer.values)
    return True


# --- the model -----------------------------------------------------------------------------------

@contextmanager
def _quiet_loading():
    """Hide the libraries' own progress bar and log noise while the weights load.

    transformers prints a tqdm bar over the state dict's keys, and on macOS torch's distributed
    redirects module logs a NOTE no one asked for; both just clutter whatever line we're showing
    of our own (``config.load_model``), so they're silenced for the one call that triggers them.
    """
    import logging

    noisy = logging.getLogger("torch.distributed.elastic.multiprocessing.redirects")
    was_level = noisy.level
    noisy.setLevel(logging.ERROR)
    hf_logging = None
    try:
        from transformers.utils import logging as hf_logging
    except ImportError:
        pass
    was_verbosity = hf_logging.get_verbosity() if hf_logging else None
    if hf_logging:
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
    try:
        yield
    finally:
        noisy.setLevel(was_level)
        if hf_logging:
            hf_logging.set_verbosity(was_verbosity)
            hf_logging.enable_progress_bar()


class LLMSolver:
    """An open-weight causal LM plus everything needed to search it under a board constraint."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None, dtype=None,
                 quiet: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        if dtype is None:  # float32 on CPU/Apple (accurate log-probs, bf16 is slow on many CPUs); native on CUDA
            dtype = "auto" if device == "cuda" else torch.float32
        elif isinstance(dtype, str) and dtype != "auto":  # "float16" / "bfloat16" / "float32"
            dtype = getattr(torch, dtype)
        self.model_name, self.device = model_name, device
        with timing.span("load tokenizer"):
            self.tok = AutoTokenizer.from_pretrained(model_name)
        with timing.span("load weights"), _quiet_loading() if quiet else nullcontext():
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()
        with timing.span("read vocabulary"):
            self._load_vocab()
        self._legal_cache: dict = {}
        # beam search, sampling and score_many: keep one copy of the prompt in the KV cache for every row, not
        # one each (``share_prompt_cache``). False = the plain cache, for comparison; same results, more memory.
        self.share_prompt = True
        # How many prompts' KV caches to keep, so a turn runs the prompt through the model once instead of
        # once per call (``_start``, ``warm_prompt``): with the 1.5B model a ~240-token prompt is 13.8 MB and
        # ~1.8s to compute but 3ms to copy. 2 = this turn's prompt and the part shared by every turn.
        # 0 = keep nothing, i.e. what every call did before: the same numbers, bit for bit.
        self.prompt_cache = 2
        # beam_search: only run a partial answer through the model once it is the one being extended
        # (``_beam_search_lazy``), not the moment it is created (``_beam_search_cached``). Same answers.
        self.lazy_beams = True
        # A smaller model that does the searching for this one (``calling.LLMTurnSolver``): it writes the
        # candidate answers and this model scores them, in one batched pass instead of ~20 sequential ones.
        self.draft: LLMSolver | None = None
        self._prompts: dict[str, tuple] = {}  # prompt -> (log-probs after it, its KV cache), oldest first

    # vocabulary ----------------------------------------------------------------------------------

    def _load_vocab(self) -> None:
        """Every token's text, split into those usable inside an answer and those that end one.

        A lone token decodes without its leading space in some tokenizers, so each one is decoded
        after a fixed sentinel token and the sentinel's text is cut off.
        """
        sentinel = self.tok.encode("A", add_special_tokens=False)
        base = self.tok.decode(sentinel)
        n = len(self.tok)
        texts = self.tok.batch_decode([sentinel + [i] for i in range(n)])
        self.token_text: dict[int, str] = {}
        end_ids = set()
        for i, t in enumerate(texts):
            s = t[len(base):]
            if not s:
                continue
            if s.startswith("\n"):
                end_ids.add(i)
            elif set(s) <= ANSWER_CHARS:
                self.token_text[i] = s
        if self.tok.eos_token_id is not None:
            end_ids.add(self.tok.eos_token_id)
        self.end_ids = self.torch.tensor(sorted(end_ids), device=self.device)
        # Group answer tokens by length, as one newline-joined string per length, for fast regex scans.
        by_len: dict[int, list[int]] = defaultdict(list)
        for i, s in self.token_text.items():
            by_len[len(s)].append(i)
        self._by_len = {}  # length -> ({character offset in joined: token id}, joined)
        for length, ids in by_len.items():
            joined = "\n".join(self.token_text[i] for i in ids)
            self._by_len[length] = ({k * (length + 1): i for k, i in enumerate(ids)}, joined)

    def legal_ids(self, board: Board, case: str | None = None) -> list:
        """For each character position of " " + board, the ids of tokens that can start there.

        ``case``: None = letters in either case; "title" / "upper" / "lower" = only that style
        (``letter_cases``).
        """
        torch = self.torch
        template = " " + board.template
        key = (template, board.called, case)
        if key in self._legal_cache:
            return self._legal_cache[key]
        with timing.span("which tokens fit", boards=1, positions=len(template)):
            allowed = "".join(c for c in LETTERS if c not in board.called)
            classes = [_char_class(t, allowed, w) for t, w in zip(template, letter_cases(template, case))]
            out = []
            for pos in range(len(template)):
                ids = []
                for length, (at_offset, joined) in self._by_len.items():
                    if pos + length > len(template):
                        continue
                    pattern = re.compile("^" + "".join(classes[pos:pos + length]) + "$", re.M)
                    ids.extend(at_offset[m.start()] for m in pattern.finditer(joined))
                out.append(torch.tensor(sorted(ids), dtype=torch.long, device=self.device))
        self._legal_cache[key] = out
        return out

    # model calls ---------------------------------------------------------------------------------

    def _encode(self, text: str):
        return self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

    def _cache_kw(self) -> str:
        """transformers >= 5.24 renamed the KV-cache argument from ``past_key_values`` to ``cache``."""
        import inspect

        return "cache" if "cache" in inspect.signature(self.model.forward).parameters else "past_key_values"

    @staticmethod
    def _cache_of(out):
        return getattr(out, "cache", None) or out.past_key_values

    def _sync(self) -> None:
        """While timing, wait for the GPU to finish what has been queued; otherwise do nothing.

        CUDA and Apple's MPS run asynchronously: ``self.model(...)`` returns once the work is
        *queued*, and the wait lands on whichever line first reads a number back to Python
        (``float()``, ``.tolist()``, ``.item()``). Without this, a stopwatch around the model call
        reads a few milliseconds and the seconds are billed to the next step that reads a value:
        the beam search's candidate loop, the fill pass's score reading. Calling this at the end of
        a timed step makes its span own its own GPU time. It is a no-op when timing is off (so a
        normal run keeps the CPU and GPU overlapped) and on the CPU, which is synchronous anyway.
        """
        if not timing.enabled():
            return
        kind = str(getattr(self, "device", "cpu")).split(":")[0]
        if kind == "cuda":
            self.torch.cuda.synchronize()
        elif kind == "mps":
            self.torch.mps.synchronize()

    def _run(self, token_ids, **kwargs):
        """One forward pass of the model: every one the solver makes goes through here, so
        ``wof.timing`` can count them (``forward``: ``passes`` rows of ``tokens`` tokens)."""
        with timing.span("forward", passes=1, rows=token_ids.shape[0], tokens=token_ids.numel()):
            with self.torch.no_grad():
                out = self.model(token_ids, **kwargs)
            self._sync()  # so this span holds the pass's GPU time, see ``_sync``
            return out

    def _encode_prompt(self, prompt: str, shared: str | None = None):
        """Run ``prompt``: (log-probs of the first answer token [1, vocab], its KV cache).

        ``shared``: a start of ``prompt`` whose cache is already kept (``prompt_parts``' first part,
        the same every turn) -- then only the rest of the prompt runs, which is a few dozen tokens
        instead of a few hundred. Ignored unless the tokenizer splits ``prompt`` there exactly, so
        the answers are always scored on the tokens the model would have been given anyway.
        """
        torch = self.torch
        ids = self._encode(prompt)
        start = self._prompts.get(shared) if shared else None
        if start is not None:
            shared_ids = self._encode(shared)
            n = shared_ids.shape[1]
            if ids.shape[1] > n and torch.equal(ids[:, :n], shared_ids):  # else the tokenizer merged the cut
                with timing.span("the rest of the prompt through the model") as t:
                    t.count(prompt_tokens=ids.shape[1] - n, shared_tokens=n)
                    cache = copy.deepcopy(start[1])
                    out = self._run(ids[:, n:], use_cache=True, **{self._cache_kw(): cache})
                    return torch.log_softmax(out.logits[:, -1].float(), dim=-1), self._cache_of(out)
        with timing.span("the prompt through the model") as t:
            t.count(prompt_tokens=ids.shape[1])
            out = self._run(ids, use_cache=True)
            return torch.log_softmax(out.logits[:, -1].float(), dim=-1), self._cache_of(out)

    def _kept(self, prompt: str, shared: str | None = None) -> tuple:
        """The kept (log-probs, KV cache) for ``prompt``, computed and kept if it isn't already.

        What this returns is the solver's own master copy, which is never handed to a caller:
        everything downstream writes into the cache it is given (``share_prompt_cache``,
        ``batch_repeat_interleave``, ``reorder_cache``, the model appending tokens), so a caller
        always gets a copy of this instead (``_start``).
        """
        hit = self._prompts.get(prompt)
        if hit is not None:
            self._prompts[prompt] = hit = self._prompts.pop(prompt)  # used most recently: evict it last
            return hit
        hit = self._encode_prompt(prompt, shared)
        while len(self._prompts) >= self.prompt_cache:
            self._prompts.pop(next(iter(self._prompts)))
        self._prompts[prompt] = hit
        return hit

    def _start(self, prompt: str, shared: str | None = None):
        """(log-probs of the first answer token [1, vocab], KV cache) for ``prompt``.

        The cache is the caller's to write into. With ``prompt_cache`` on, the prompt is only put
        through the model the first time a turn asks for it and every later call gets a copy of
        that cache, which costs milliseconds against a second or more (``warm_prompt``).
        """
        if not self.prompt_cache:
            return self._encode_prompt(prompt, shared)
        logp, cache = self._kept(prompt, shared)
        with timing.span("copy the prompt's cache"):
            out = logp, copy.deepcopy(cache)
            self._sync()
            return out

    def warm_prompt(self, prompt: str, shared: str | None = None) -> None:
        """Put ``prompt``'s KV cache in the solver's cache, ready for this turn's calls to copy.

        A turn asks the model for the same prompt several times -- the beam search, the fill pass's
        ``score_many``, each ``score`` -- and each of those would otherwise run the whole prompt
        again. Call this once when the turn's prompt is built and they all reuse one cache.

        ``shared``: the part of ``prompt`` that will be the same next turn as well (the header and
        the worked examples: ``prompt_parts``). It is kept too, so every later turn only runs its
        own block. That costs one extra pass on the first turn and saves most of one on every turn
        after it, so pass it when the examples don't change, and leave it out when they do
        (``example_reveals(mode="same")``).
        """
        if not self.prompt_cache or prompt in self._prompts:
            return
        if shared and shared != prompt:
            self._kept(shared)
        self._kept(prompt, shared)

    def forget_prompts(self) -> None:
        """Drop the kept prompt caches (a few MB each; a new game's prompts replace them anyway)."""
        self._prompts.clear()

    def _step(self, token_ids, cache):
        """Feed one token per row: (log-probs of the next token [rows, vocab], cache)."""
        out = self._run(token_ids[:, None], use_cache=True, **{self._cache_kw(): cache})
        with timing.span("log-probs"):
            logp = self.torch.log_softmax(out.logits[:, -1].float(), dim=-1)
            self._sync()
            return logp, self._cache_of(out)

    def _end_logprob(self, logp_row) -> float:
        return float(self.torch.logsumexp(logp_row[self.end_ids], dim=0))

    # one prediction, in full ---------------------------------------------------------------------

    def next_tokens(self, prompt: str, board: Board, prefix: str = "", top: int = 15,
                    case: str | None = None) -> TokenTable:
        """What the model predicts right after ``prompt`` + " " + ``prefix`` (prefix = answer so far).

        Shows the model's raw top tokens (most of which usually DON'T fit the board), how much of
        its probability falls on tokens that do fit, and the top fitting ones.
        """
        torch = self.torch
        template = " " + board.template
        text = " " + prefix if prefix else ""
        if not prefix_ok(template, frozenset(c for c in LETTERS if c not in board.called), text, case):
            raise ValueError(f"prefix {prefix!r} doesn't fit the board {board.template!r}")
        ids = self._encode(prompt)
        if text:
            ids = torch.cat([ids, self._encode(text)], dim=1)
        with torch.no_grad():
            logp = torch.log_softmax(self._run(ids).logits[0, -1].float(), dim=-1)
        pos = len(text)
        if pos == len(template):
            legal = self.end_ids
        else:
            legal = self.legal_ids(board, case)[pos]
        legal_set = set(legal.tolist())
        vals, idx = logp.topk(top)
        rows = [(self.tok.decode([i]), math.exp(v), i in legal_set) for v, i in zip(vals.tolist(), idx.tolist())]
        lv, li = logp[legal].topk(min(top, len(legal)))
        top_fit = [(self.token_text.get(int(legal[j]), self.tok.decode([int(legal[j])])), math.exp(v))
                   for v, j in zip(lv.tolist(), li.tolist())]
        return TokenTable(prefix, rows, float(torch.logsumexp(logp[legal], 0).exp()), top_fit,
                          ends_here=pos == len(template))

    def score(self, prompt: str, board: Board, text: str, case: str | None = None) -> Path:
        """Force the model to write ``text`` (e.g. the true answer): its probability, token by token.

        ``case`` only changes each step's fit mass (which tokens count as fitting), not the score.
        Every step's ``fit_logmass`` is filled in, since this is the call a person looks at.

        One answer through ``score_many``, which runs the prompt (or reuses its cache) and then only
        the answer's own tokens. Hand it every answer you have instead, if you have several.
        """
        return self.score_many(prompt, board, [text], case=case, fit_mass=True)[0]

    def _forced_path(self, text: str, token_ids: list[int], logp, legal) -> Path:
        """``text`` written as ``token_ids``; ``logp[k]`` = log-probs of token k (``logp[len]`` = after the last)."""
        torch = self.torch
        steps, pos = [], 0
        for k, tid in enumerate(token_ids):
            row = logp[k]
            s = self.token_text.get(tid) or self.tok.decode([tid])
            fit = float(torch.logsumexp(row[legal[pos]], 0)) if pos < len(legal) and len(legal[pos]) else -math.inf
            steps.append(TokenStep(s, float(row[tid]), fit))
            pos += len(s)
        return Path(text, steps, end_logprob=self._end_logprob(logp[len(token_ids)]))

    def _scored_path(self, text: str, token_ids: list[int], logprobs: list[float], end: float) -> Path:
        """``text`` written as ``token_ids`` with the model's log P for each token already read off.

        What ``_forced_path`` builds minus the fit mass: ``TokenStep.fit_logmass`` is ``nan``
        ("not measured"), because measuring it costs a ``logsumexp`` and a device-to-host read per
        token and only the answer-by-answer printouts use it (``score`` still fills it in).
        """
        steps = [TokenStep(self.token_text.get(tid) or self.tok.decode([tid]), lp, math.nan)
                 for tid, lp in zip(token_ids, logprobs)]
        return Path(text, steps, end_logprob=end)

    @timing.timed("score the answers")
    def score_many(self, prompt: str, board: Board, texts: list[str], case: str | None = None,
                   batch: int = 16, prefixes: list[str] | None = None, fit_mass: bool = False) -> list[Path]:
        """``score`` for many answers at once: the prompt runs once, the answers in batches after it.

        Same numbers as calling ``score`` on each (up to float rounding).

        ``fit_mass``: also fill in each step's ``fit_logmass`` (the share of the model's probability
        on board-fitting tokens there), which is for display and costs a small device read per
        token. Off by default, which leaves it ``nan`` and reads each batch's scores in a few bulk
        transfers instead; the log P of every answer is the same either way.

        ``prefixes``: optionally one per text, a start that ``" " + text`` begins with and that
        other texts share (``fill_slots`` passes the words before the one it swaps, e.g. " A" for
        every " A ____ Come True"). Each distinct prefix then runs through the model once, after the
        prompt, and only the rest of each answer runs per answer: same numbers, less work. A text
        whose tokens don't begin with its prefix's tokens (the tokenizer merged across the cut) is
        scored the plain way, so this can never change a score.
        """
        torch = self.torch
        if not texts:
            return []
        legal = self.legal_ids(board, case)
        logp0, cache0 = self._start(prompt)
        with timing.span("tokenize the answers", answers=len(texts)):
            enc = [self._encode(" " + t)[0].tolist() for t in texts]
            # Group the texts by the prefix they'll actually share ("" = none: start right after the prompt)
            prefix_ids: dict[str, list[int]] = {}
            groups: dict[str, list[int]] = defaultdict(list)
            for k, e in enumerate(enc):
                p = prefixes[k] if prefixes else ""
                if p and p not in prefix_ids:
                    prefix_ids[p] = self._encode(p)[0].tolist()
                ids = prefix_ids.get(p, [])
                ok = p and (" " + texts[k]).startswith(p) and len(e) > len(ids) and e[:len(ids)] == ids
                groups[p if ok else ""].append(k)
        out_paths: list[Path | None] = [None] * len(texts)
        for p, ks in groups.items():
            if not p:
                start_rows, cache_start, m = logp0, cache0, 0
            else:
                ids = prefix_ids[p]
                m = len(ids)
                with timing.span("the shared words through the model"):
                    with timing.span("copy the cache"):
                        cache_start = copy.deepcopy(cache0)
                        self._sync()
                    o = self._run(torch.tensor([ids], device=self.device), use_cache=True,
                                  **{self._cache_kw(): cache_start})
                    cache_start = self._cache_of(o)
                    # row k = log-probs of token k: the prompt's last row, then one per prefix token
                    start_rows = torch.cat([logp0, torch.log_softmax(o.logits[0].float(), dim=-1)], dim=0)
            if not fit_mass and m:  # the prefix's own tokens are the same for every answer in the group
                prefix_lp = start_rows[torch.arange(m, device=self.device),
                                       torch.tensor(prefix_ids[p], device=self.device)].tolist()
            else:
                prefix_lp = []
            for at in range(0, len(ks), batch):
                chunk = ks[at:at + batch]
                rest = [enc[k][m:] for k in chunk]
                T = max(len(r) for r in rest)
                filler = int(self.end_ids[0])
                tokens = torch.tensor([r + [filler] * (T - len(r)) for r in rest], device=self.device)
                with timing.span("copy the cache", answers=len(chunk)):
                    cache = copy.deepcopy(cache_start)
                    if self.share_prompt:
                        share_prompt_cache(cache)
                    cache.batch_repeat_interleave(len(chunk))
                    self._sync()
                # right padding: a real token never attends to the padding after it
                out = self._run(tokens, use_cache=True, **{self._cache_kw(): cache})
                if fit_mass:
                    with timing.span("log-probs", answers=len(chunk)):
                        logp = torch.log_softmax(out.logits.float(), dim=-1)
                        self._sync()
                    with timing.span("read the scores", answers=len(chunk)):
                        for b, (k, r) in enumerate(zip(chunk, rest)):
                            rows = torch.cat([start_rows, logp[b, :len(r)]], dim=0)
                            out_paths[k] = self._forced_path(texts[k], enc[k], rows, legal)
                    continue
                # No fit mass wanted: gather the one log P each token needs instead of materializing
                # [answers, tokens, vocabulary] log-probs, and read everything in three bulk transfers.
                # log P(token) = its logit - logsumexp(logits), the same quantity ``log_softmax`` gives.
                with timing.span("log-probs", answers=len(chunk)):
                    logits = out.logits.float()                                    # [B, T, V]
                    lse = torch.logsumexp(logits, dim=-1)                          # [B, T]
                    first = start_rows[m].gather(0, tokens[:, 0])                  # [B]: the first token after the prefix
                    if T > 1:  # token t+1 is predicted by the row after token t
                        later = logits[:, :-1].gather(2, tokens[:, 1:, None])[..., 0] - lse[:, :-1]
                    else:
                        later = first[:, None][:, :0]
                    stop = torch.logsumexp(logits[:, :, self.end_ids], dim=-1) - lse   # [B, T]: P(newline) after each token
                    last = torch.tensor([len(r) - 1 for r in rest], device=self.device)
                    stop = stop.gather(1, last[:, None])[:, 0]                     # after each answer's last real token
                    self._sync()
                with timing.span("read the scores", answers=len(chunk)):
                    first, later, stop = first.tolist(), later.tolist(), stop.tolist()
                    for b, (k, r) in enumerate(zip(chunk, rest)):
                        lps = prefix_lp + [first[b]] + later[b][:len(r) - 1]
                        out_paths[k] = self._scored_path(texts[k], enc[k], lps, stop[b])
        return out_paths

    @timing.timed("fill a word")
    def fill_slots(self, prompt: str, board: Board, result: SearchResult, vocab, *,
                   min_confidence: float = 0.8, contexts: int = 2, max_words: int = 300, keep: int = 8,
                   case: str | None = None, batch: int = 16, exclude: set[str] = frozenset(),
                   max_slots: int | None = None, skip=frozenset(), share_prefix: bool = True) -> FillResult:
        """Fill one open board word with every word that fits it, holding the rest of the phrase fixed.

        For "A WISH COME TRUE" the search finds "A Fish Come True" / "A City Come True": "COME TRUE"
        is settled, word 2 isn't, and "Wish" never comes up because " A W" is an unlikely *start*
        and the search works left to right. Scored whole, the truth beats both by ~80x. So:

        - per-word confidence: ``slots.word_marginals`` over the answers found (``result``);
        - every board word with a hidden letter whose OTHER hidden words are all at
          ``min_confidence`` or more is open (``slots.open_slots``; the answers can be sure of the
          open word itself, e.g. "FISH" at 99%, and it's still worth checking);
        - into it go every word that fits it, written in the case of the word it replaces: the ones
          from ``vocab`` (``slots.slot_words``, e.g. ``slots.build_vocab(examples)`` plus a word
          list), and the words the search itself wrote there (``result.words``);
        - the rest of the phrase comes from the best ``contexts`` answers that differ outside the
          open word (usually one: "A City Come True" and "A Fish Come True" are the same context);
        - every new answer that fits the board is scored whole (``score_many``: the model's full
          log P, the same footing as the search's own answers), and the best ``keep`` that score
          at least as well as the worst answer ``result`` kept are returned.

        This only changes where the solver looks, never what it believes: the new answers join
        the search's answers, nothing is removed, so if the "settled" words were wrong, the old
        answers are still there. ``exclude``: answers (normalized) to leave out, e.g. ones already
        added some other way. ``FillResult.slots`` says what was tried, for the turn printout.

        Speed (every fill is a whole answer through the model, so a turn can mean ~1,000 of them):

        - ``max_words`` is a **gate**, not a cap: a board word whose pattern admits more than this
          many of ``vocab``'s words is skipped for now (``FillResult.skipped``, reason "too many
          words fit"), and one that admits fewer has every one of them tried. The reasoning: this
          pass exists to find the single word that completes an almost-settled phrase, and a slot
          where a thousand words still fit is not that -- the next revealed letter usually cuts the
          count by an order of magnitude, and until then a model pass per word buys very little.
          Truncating to the first ``max_words`` instead would spend the most time on exactly the
          slots where the list's ordering is least meaningful. The words the search itself wrote
          there are a separate ``max_words``, kept whether or not the list's were gated out, and
          ranked by the best log P of a partial answer that wrote each one -- a real ordering, so
          truncating those IS worth it. A wide search can write over a thousand words into one
          slot, so this bound matters: at most ``2 x max_words x contexts`` answers are scored for
          a board word. On a laptop CPU, batch 32, ~300 fills is ~5s with a 0.5B model, ~24s with
          a 1.5B one.
        - ``max_slots``: fill at most this many board words this call, the least settled first
          (lowest share for its own most likely word). ``None`` = every open word.
        - ``skip``: keys from earlier turns' ``FillResult.done``. A (board word, its pattern on the
          board, context) already filled is left alone: nothing about it changed, and what it found
          then is still among the answers if it was any good (``LLMTurnSolver`` carries last turn's
          best answers forward). A new letter in that word or a different context fills it again.
        - ``share_prefix``: score the words before the open one once per context rather than once
          per fill (``score_many(prefixes=)``). Same numbers either way.
        """
        from .slots import match_case, open_slots, slot_words, top_word, word_marginals

        with timing.span("which word is open", answers=len(result.paths)):
            weights = result.answer_logweights()
            if not weights or not result.paths:
                return FillResult([], [])
            top = max(weights.values())
            marginals = word_marginals({a: math.exp(w - top) for a, w in weights.items()}, board)
            slots = open_slots(marginals, board, min_confidence)
        if not slots:
            return FillResult([], [])
        template = " " + board.template
        spans = word_spans(template)
        floor = min(p.logprob for p in result.paths)
        ranked = sorted(result.paths, key=lambda p: -p.logprob)
        seen = set(weights) | set(exclude)
        variants: dict[str, tuple[int, str, str]] = {}  # normalized -> (slot, text to score, shared prefix)
        report = []
        own = {i: top_word(marginals[i])[1] for i, _ in slots}
        done: set = set()
        skipped: list[dict] = []
        n_filled = 0
        for i, conf in sorted(slots, key=lambda s: own[s[0]]):  # least settled word first
            pattern = board_word(board, i)
            if max_slots is not None and n_filled >= max_slots:
                skipped.append({"word": i, "pattern": pattern, "reason": "max_slots"})
                continue
            a, b = spans[i]
            picked, keys = [], set()
            for p in ranked:  # the best answers that differ outside the open word
                text = " " + p.text.lstrip(" ")
                if len(text) != len(template):
                    continue
                key = normalize(text[:a] + "_" * (b - a) + text[b:])
                if key not in keys:
                    keys.add(key)
                    picked.append((text, key))
                if len(picked) >= contexts:
                    break
            fresh = [(text, key) for text, key in picked if (i, pattern, key) not in skip]
            if picked and not fresh:
                skipped.append({"word": i, "pattern": pattern, "reason": "unchanged"})
                continue
            # Every word list word that fits -- unless far too many do, in which case this slot
            # isn't settled enough to be worth a model pass each (see the docstring).
            with timing.span("words that fit it", slots=1, vocabulary=len(vocab)) as t:
                words = slot_words(board, i, vocab)
                t.count(fit=len(words))
            loose = max_words is not None and len(words) > max_words
            if loose:
                words = []
            # ... plus the words the search itself wrote here, the best ``max_words`` of them. Their
            # ranking is the best log P of a partial answer that wrote the word, which is real
            # evidence, so these are worth trying even when the list's own words were gated out.
            searched = result.words[i] if i < len(result.words) else {}
            have = set(words)
            for w in slot_words(board, i, {normalize(w): s for w, s in searched.items()}, max_words):
                if w not in have:
                    words.append(w)
                    have.add(w)
            if not words:
                skipped.append({"word": i, "pattern": pattern,
                                "reason": "too many words fit" if loose else "no word fits"})
                continue
            n_tried = 0
            with timing.span("write them into the board", words=len(words) * len(fresh)):
                for text, key in fresh:
                    done.add((i, pattern, key))
                    old = text[a:b]
                    for w in words:
                        t = text[:a] + match_case(w, old) + text[b:]
                        norm = normalize(t)
                        if norm in seen or norm in variants or not board.consistent(norm):
                            continue
                        variants[norm] = (i, t[1:], t[:a - 1] if share_prefix else "")
                        n_tried += 1
            n_filled += n_tried > 0
            locked = [(j, *top_word(marginals[j])) for j in range(len(marginals))
                      if j != i and HIDDEN in board_word(board, j)]
            report.append({"word": i, "pattern": pattern, "confidence": conf, "locked": locked,
                           "contexts": [t[1:] for t, _ in fresh], "tried": n_tried, "best": None, "added": []})
        if not variants:
            return FillResult([], report, done=done, skipped=skipped)
        texts = [t for _, t, _ in variants.values()]
        scored = self.score_many(prompt, board, texts, case=case, batch=batch,
                                 prefixes=[p for _, _, p in variants.values()])
        with timing.span("keep the best fills", answers=len(scored)):
            by_slot: dict[int, list[Path]] = defaultdict(list)
            for (i, _, _), path in zip(variants.values(), scored):
                by_slot[i].append(path)
            good = sorted((p for p in scored if p.logprob >= floor), key=lambda p: -p.logprob)[:keep]
            kept = {id(p) for p in good}
            for r in report:
                paths = sorted(by_slot.get(r["word"], []), key=lambda p: -p.logprob)
                if paths:
                    r["best"] = (paths[0].answer, paths[0].logprob)
                r["added"] = [p.answer for p in paths if id(p) in kept]
        return FillResult(good, report, top_logprob=top, done=done, skipped=skipped)

    # search --------------------------------------------------------------------------------------

    @timing.timed("beam search")
    def beam_search(self, prompt: str, board: Board, beams: int = 16, keep: int | None = None,
                    trace_top: int = 8, max_per_first_word: int | None = None,
                    case: str | None = None, expand: int | None = None,
                    window: int = 1, margin: float | None = None) -> SearchResult:
        """The most likely board-fitting answers, found by beam search under the board constraint.

        Two implementations of the same search (``LLMSolver.lazy_beams`` picks, on by default):
        ``_beam_search_lazy`` only puts a partial answer through the model once its position is
        the one being extended, and ``_beam_search_cached`` does it the moment it is created.
        They find the same answers; see ``_beam_search_lazy`` for why the first is cheaper and
        for ``window`` and ``margin``, which only it supports. The rest of this description is
        the search itself, and applies to both.

        The search is **position-synchronous**: only partial answers that have written the same
        number of board characters are ever compared, and at most ``beams`` are kept at each
        position. Every step extends the partial answers that are furthest behind; the ones ahead
        wait for the others to catch up. That matters because a partial answer's log P only ever
        goes down as it grows, so comparing " Keeping" (8 characters, its cost paid) with " Me"
        (3 characters, most of its cost still to come) is unfair to the longer one. Ranking every
        live beam together instead, as plain beam search does, threw out whole-word starts in
        favour of fragments that turned into junk ("Meehahs Hae Hahs", log P -53, while the true
        "Keeping The Main Thing The Main Thing" scored -36.5 and was never found at all).

        A beam that fills the board is finished by adding log P(stop). Returns up to ``keep``
        (default ``beams``) finished answers, best first.

        ``max_per_first_word``: at most this many beams per position may share a first word
        (case-folded, e.g. "KFC" in " KFC Manager" and " Kfc Colonel"), so one likely first word
        can't take most of the beams with its endings. "First word" means the first word that
        still has a hidden letter (``open_word``): once letters are called, a fully revealed first
        word (often just "A" or "THE") is shared by every answer, and capping on it would cap the
        whole search. Scores are unchanged; the cap only changes which answers get found.
        ``None`` = no cap, which is the better setting with a generous ``expand``.

        ``case``: write the answer only in this style ("title" / "upper" / "lower", see
        ``letter_cases``); ``None`` = either case. Use the examples' style ("title") once the board
        shows revealed letters, or the model copies the board line in capitals.

        ``expand``: how many next tokens each partial answer tries (its likeliest board-fitting
        ones); ``None`` = ``beams``. The extensions still compete for the ``beams`` places at their
        position, so this only lets a lower-ranked token that leads somewhere likely through. Cheap:
        the model only runs on the partial answers kept, so more tokens tried costs little.

        Everything shares one batched KV cache, holding the prompt once for every row
        (``share_prompt_cache``; ``LLMSolver.share_prompt``). A waiting row is fed a padding token
        that the attention mask hides, and each row's real tokens get their own position ids, so
        rows with different numbers of tokens still run in one batch (the same trick as
        left-padded batch generation).

        The result's ``words`` lists every word the search wrote in each board word, which
        ``fill_slots`` draws on.

        ``window`` / ``margin``: see ``_beam_search_lazy`` (they change which answers are found).
        """
        if self.lazy_beams:
            res = self._beam_search_lazy(prompt, board, beams, keep, trace_top, max_per_first_word,
                                         case, expand, window, margin)
            if res is not None:
                return res
        if window != 1 or margin is not None:
            raise ValueError("window and margin need the lazy search: LLMSolver.lazy_beams must be on, "
                             "with a transformers version whose KV cache can share the prompt")
        return self._beam_search_cached(prompt, board, beams, keep, trace_top, max_per_first_word, case, expand)

    def _beam_search_cached(self, prompt: str, board: Board, beams: int, keep: int | None,
                            trace_top: int, max_per_first_word: int | None, case: str | None,
                            expand: int | None) -> SearchResult:
        """``beam_search`` the way it first worked: every partial answer is put through the model
        the moment it is created, so a batch holds all the live ones (waiting ones as masked padding)."""
        torch = self.torch
        keep = keep or beams
        template = " " + board.template
        L = len(template)
        legal = self.legal_ids(board, case)
        logp0, cache = self._start(prompt)
        n_prompt = cache.get_seq_length()
        if self.share_prompt:
            share_prompt_cache(cache)  # one copy of the prompt for every row (see the function)
        filler = int(self.end_ids[0])
        # One row per partial answer. logp: its next-token log-probs (from its last real token).
        rows: list[dict] = [{"score": 0.0, "text": "", "steps": [], "n": 0}]
        logp = logp0
        mask = torch.ones(1, n_prompt, dtype=torch.long, device=self.device)
        finished: list[Path] = []
        trace: list[dict] = []
        capped_total = 0
        bank = _WordBank(template)
        while rows:
            p_min = min(len(r["text"]) for r in rows)
            # Extend every row at p_min; the rest wait.
            with timing.span("next tokens for each beam", steps=1, beams=len(rows)) as t:
                # Every row at p_min picks from the same legal tokens, so the whole frontier is one
                # gather, one logsumexp and one top-k, then three bulk reads. (One row at a time it
                # was ~3 device reads per row per step, which on a GPU is where the wait for the
                # step's forward pass ends up.)
                front = [i for i, r in enumerate(rows) if len(r["text"]) == p_min]
                ids = legal[p_min]
                grown: dict[int, tuple[float, list[float], list[int]]] = {}
                if front and len(ids):
                    sub = logp[torch.tensor(front, device=self.device)[:, None], ids]  # [frontier, fitting tokens]
                    vals, j = sub.topk(min(expand or beams, len(ids)), dim=1)
                    fits = torch.logsumexp(sub, dim=1).tolist()
                    toks, vals = ids[j].tolist(), vals.tolist()
                    grown = {i: (fits[k], vals[k], toks[k]) for k, i in enumerate(front)}
                t.count(frontier=len(front))
                cands = []  # (score, text, steps, parent row, token id or None)
                for i, r in enumerate(rows):
                    if len(r["text"]) != p_min:
                        cands.append((r["score"], r["text"], r["steps"], i, None))
                    elif i in grown:  # (a frontier row with no token that fits is dropped)
                        fit, vs, tids = grown[i]
                        for v, tid in zip(vs, tids):
                            s = self.token_text[tid]
                            text = r["text"] + s
                            cands.append((r["score"] + v, text, r["steps"] + [TokenStep(s, v, fit)], i, tid))
                            bank.add(text, p_min, r["score"] + v)
            # Keep the best `beams` at each position (first-word cap applied within each position).
            with timing.span("keep the best beams", candidates=len(cands)):
                cands.sort(key=lambda c: -c[0])
                per_pos: dict[int, int] = defaultdict(int)
                per_word: dict[tuple[int, str], int] = defaultdict(int)
                kept, capped = [], 0
                for c in cands:
                    pos = len(c[1])
                    if per_pos[pos] >= beams:
                        continue
                    if max_per_first_word:
                        key = open_word(c[1], template)
                        if key is not None and per_word[(pos, key)] >= max_per_first_word:
                            capped += 1
                            continue
                        per_word[(pos, key)] += 1
                    per_pos[pos] += 1
                    kept.append(c)
                capped_total += capped
                at_min = sorted((c for c in kept if c[4] is not None), key=lambda c: -c[0])
                trace.append({
                    "step": len(trace),
                    "position": p_min,
                    "live": [(c[1], c[0]) for c in at_min[:trace_top]],
                    "n_live": len(kept),
                    "finished": [(p.text, p.logprob) for p in sorted(finished, key=lambda p: -p.logprob)[:trace_top]],
                    "n_finished": len(finished),
                    "capped": capped,
                })
            if not kept:
                break
            # One batched forward: new rows feed their token, waiting rows a masked filler.
            with timing.span("the beams through the model", beams=len(kept)):
                with timing.span("reorder the cache"):
                    parents = torch.tensor([c[3] for c in kept], device=self.device)
                    cache.reorder_cache(parents)
                    mask = mask[parents]
                    new = torch.tensor([c[4] is not None for c in kept], device=self.device)
                    mask = torch.cat([mask, new.long()[:, None]], dim=1)
                    n_real = [rows[c[3]]["n"] for c in kept]
                    tokens = torch.tensor([c[4] if c[4] is not None else filler for c in kept], device=self.device)
                    pos_ids = torch.tensor([n_prompt + n for n in n_real], device=self.device)[:, None]
                    self._sync()
                out = self._run(tokens[:, None], attention_mask=mask, position_ids=pos_ids, use_cache=True,
                                **{self._cache_kw(): cache})
                with timing.span("log-probs", beams=len(kept)):
                    step_logp = torch.log_softmax(out.logits[:, -1].float(), dim=-1)
                    cache = self._cache_of(out)
                    old_logp = logp[parents]
                    logp = torch.where(new[:, None], step_logp, old_logp)
                    self._sync()
                    rows = [{"score": c[0], "text": c[1], "steps": c[2], "n": n + (c[4] is not None)}
                            for c, n in zip(kept, n_real)]
            # Rows that just filled the board are finished: add log P(stop), drop them.
            done = [i for i, r in enumerate(rows) if len(r["text"]) == L]
            if done:
                with timing.span("finish the answers", answers=len(done)):
                    # log P(stop) for every finished row in one read, not one per row
                    stops = torch.logsumexp(logp[torch.tensor(done, device=self.device)][:, self.end_ids],
                                            dim=1).tolist()
                    for i, stop in zip(done, stops):
                        finished.append(Path(rows[i]["text"], rows[i]["steps"], end_logprob=stop))
                    stay = [i for i in range(len(rows)) if len(rows[i]["text"]) < L]
                    rows = [rows[i] for i in stay]
                    if stay:
                        idx = torch.tensor(stay, device=self.device)
                        cache.reorder_cache(idx)
                        mask, logp = mask[idx], logp[idx]
                        self._sync()
        finished.sort(key=lambda p: -p.logprob)
        timing.count(answers=len(finished))
        return SearchResult("beam", prompt, board, finished[:keep], trace, words=bank.words)

    def _beam_search_lazy(self, prompt: str, board: Board, beams: int, keep: int | None, trace_top: int,
                          max_per_first_word: int | None, case: str | None, expand: int | None,
                          window: int, margin: float | None) -> SearchResult | None:
        """The same search as ``_beam_search_cached``, but a partial answer only runs when it is needed.

        In the first version every partial answer goes through the model the moment it is created,
        in one batch with everything else alive: ~16 answers that are being extended, plus ~16 per
        position ahead of them that are only waiting (fed a masked padding token), plus ones that
        a better arrival at their position will push out before they are ever extended. Here a
        candidate is just ``(parent, token, score)`` until its position is the one being
        extended, and only then does it run: one token on top of its parent's cached keys and
        values. So a pass is at most ``beams`` rows instead of everything alive, nothing is run
        that gets pruned first, and a row has no cache of its own until it has run (so no cache
        reordering, no padding rows). The answers are the same: which candidates survive at a
        position depends only on their scores, not on when they ran (the log-probs differ by float
        rounding, since the rows are batched differently).

        ``window``: how many board positions to extend in one pass. 1 (the default) is the
        position-synchronous search exactly: nothing at position *p* is extended before everything
        that could still arrive at *p* has. A larger window extends positions ``p_min`` through
        ``p_min + window - 1`` together, which needs ~``window``-fold fewer passes (a pass costs
        about the same however few rows it holds) but extends some candidates before the better
        ones have arrived at their position. So it is a different search, not a shortcut to the
        same one: those early rows are wasted work when the better ones would have pushed them
        out, and their children can take the places of candidates the exact search keeps at later
        positions. Probabilities are still the model's own; which answers are found shifts at the
        margin (for the better or the worse), which is for the game results to say.

        It also saves fewer passes than the arithmetic suggests. A candidate one position ahead of
        a row that has just run (any one-character token) has to wait for the next pass whatever
        the window is, so the number of passes is the length of the longest chain of tokens among
        the kept answers, not the number of positions divided by the window. Measure before
        trusting it.

        ``margin``: drop a candidate more than this many nats behind the best at its position
        (``None`` = keep ``beams`` regardless). Fewer rows per pass once a few answers dominate,
        e.g. late in a game; it can lose answers the plain search finds.

        Returns ``None`` if this ``transformers`` version's cache can't share the prompt between
        rows, which this search needs (``beam_search`` then uses ``_beam_search_cached``).
        """
        torch = self.torch
        if window < 1:
            raise ValueError("window must be at least 1")
        keep = keep or beams
        template = " " + board.template
        L = len(template)
        legal = self.legal_ids(board, case)
        logp0, cache = self._start(prompt)
        if not self.share_prompt or not share_prompt_cache(cache):
            return None
        n_prompt = cache.get_seq_length()
        layers = cache.layers
        nl = len(layers)
        _, kv_heads, _, head_dim = layers[0].prefix_keys.shape
        dev = self.device

        class Node:  # a partial answer that has run: ``kv`` = its answer tokens' keys and values, all layers
            __slots__ = ("score", "text", "steps", "n", "kv")

            def __init__(self, score, text, steps, n, kv):
                self.score, self.text, self.steps, self.n, self.kv = score, text, steps, n, kv

        root = Node(0.0, "", [], 0, None)
        # position -> candidates there (score, text, steps, parent Node, token id), best first
        pending: dict[int, list] = defaultdict(list)
        finished: list[Path] = []
        trace: list[dict] = []
        bank = _WordBank(template)
        nodes, logp = [root], logp0  # the answers about to be extended and their next-token log-probs
        while True:
            if nodes:
                with timing.span("next tokens for each beam", steps=1, beams=len(nodes)):
                    # Rows at the same position pick from the same legal tokens, so each position is one
                    # gather, one logsumexp and one top-k, then three bulk reads.
                    by_pos: dict[int, list[int]] = defaultdict(list)
                    for k, nd in enumerate(nodes):
                        by_pos[len(nd.text)].append(k)
                    grown: dict[int, tuple] = {}
                    for pos, ks in by_pos.items():
                        ids = legal[pos]
                        if not len(ids):  # nothing fits here: these answers are dead ends
                            continue
                        sub = logp[torch.tensor(ks, device=dev)[:, None], ids]  # [rows here, fitting tokens]
                        vals, j = sub.topk(min(expand or beams, len(ids)), dim=1)
                        fits = torch.logsumexp(sub, dim=1).tolist()
                        toks, vals = ids[j].tolist(), vals.tolist()
                        for r, k in enumerate(ks):
                            grown[k] = (fits[r], vals[r], toks[r])
                    fresh = []
                    for k, nd in enumerate(nodes):
                        if k not in grown:
                            continue
                        fit, vs, tids = grown[k]
                        for v, tid in zip(vs, tids):
                            tok = self.token_text[tid]
                            text = nd.text + tok
                            fresh.append((nd.score + v, text, nd.steps + [TokenStep(tok, v, fit)], nd, tid))
                            bank.add(text, len(nd.text), nd.score + v)
                with timing.span("keep the best beams", candidates=len(fresh)):
                    # Keep the best `beams` at each position the new candidates landed on (and the
                    # first-word cap, and the margin, within each position).
                    landing: dict[int, list] = defaultdict(list)
                    for c in fresh:
                        landing[len(c[1])].append(c)
                    new_ids, capped, new_kept = {id(c) for c in fresh}, 0, []
                    for pos, news in landing.items():
                        pool = sorted(pending[pos] + news, key=lambda c: -c[0])
                        floor = pool[0][0] - margin if margin is not None else -math.inf
                        per_word: dict[str | None, int] = defaultdict(int)
                        kept = []
                        for c in pool:
                            if len(kept) >= beams or c[0] < floor:
                                continue
                            if max_per_first_word:
                                key = open_word(c[1], template)
                                if key is not None and per_word[key] >= max_per_first_word:
                                    capped += 1
                                    continue
                                per_word[key] += 1
                            kept.append(c)
                        pending[pos] = kept
                        new_kept += [c for c in kept if id(c) in new_ids]
                    new_kept.sort(key=lambda c: -c[0])
                    trace.append({
                        "step": len(trace),
                        "position": min(len(nd.text) for nd in nodes),
                        "rows": len(nodes),  # partial answers extended this pass
                        "live": [(c[1], c[0]) for c in new_kept[:trace_top]],
                        "n_live": sum(len(v) for v in pending.values()),
                        "finished": [(p.text, p.logprob) for p in sorted(finished, key=lambda p: -p.logprob)[:trace_top]],
                        "n_finished": len(finished),
                        "capped": capped,
                    })
            # Answers that fill the board run in the very next pass, to be finished with log P(stop), and
            # leave: as in the first version, where they were finished the step they were made, so the
            # `beams` cap at the last position starts over every step and a search can finish more
            # answers than it has beams (what makes ``keep`` larger than ``beams`` worth having).
            frontier = pending.pop(L, [])
            pending = defaultdict(list, {q: v for q, v in pending.items() if v})
            if not pending and not frontier:
                break
            # The rest of the pass: every candidate at the front `window` positions, each on its parent's cache.
            if pending:
                p_min = min(pending)
                frontier += [c for q in sorted(pending) if q < p_min + window for c in pending.pop(q)]
            with timing.span("the beams through the model", beams=len(frontier)):
                with timing.span("stack the parents' caches"):
                    parents = [c[3] for c in frontier]
                    ns = [p.n for p in parents]
                    deepest = max(ns)
                    if deepest:  # every parent's keys and values, padded on the right to the deepest one
                        zero = layers[0].prefix_keys.new_zeros(2 * nl, kv_heads, deepest, head_dim)
                        stack = torch.stack([zero[:, :, :deepest] if p.kv is None else
                                             torch.nn.functional.pad(p.kv, (0, 0, 0, deepest - p.n))
                                             for p in parents])  # [rows, 2 * layers, kv heads, deepest, dim]
                        for i, layer in enumerate(layers):
                            layer.keys, layer.values = stack[:, 2 * i], stack[:, 2 * i + 1]
                    else:
                        stack = None
                        empty = layers[0].prefix_keys.new_zeros(len(frontier), kv_heads, 0, head_dim)
                        for layer in layers:
                            layer.keys = layer.values = empty
                    n_t = torch.tensor(ns, device=dev)
                    # a row sees the prompt, its own parent's tokens (not the padding after them) and itself
                    mask = torch.cat([torch.ones(len(ns), n_prompt, dtype=torch.long, device=dev),
                                      (torch.arange(deepest, device=dev)[None] < n_t[:, None]).long(),
                                      torch.ones(len(ns), 1, dtype=torch.long, device=dev)], dim=1)
                    tokens = torch.tensor([c[4] for c in frontier], device=dev)
                    pos_ids = (n_prompt + n_t)[:, None]
                    self._sync()
                out = self._run(tokens[:, None], attention_mask=mask, position_ids=pos_ids, use_cache=True,
                                **{self._cache_kw(): cache})
                cache = self._cache_of(out)
                layers = cache.layers
                with timing.span("log-probs", beams=len(frontier)):
                    logp = torch.log_softmax(out.logits[:, -1].float(), dim=-1)
                    # this token's keys and values, to hand to its own children
                    new = torch.stack([t[:, :, -1:] for layer in layers for t in (layer.keys, layer.values)], dim=1)
                    self._sync()
                done = [b for b, c in enumerate(frontier) if len(c[1]) == L]
                if done:  # filled the board: add log P(stop) and finish
                    with timing.span("finish the answers", answers=len(done)):
                        stops = torch.logsumexp(logp[torch.tensor(done, device=dev)][:, self.end_ids], dim=1).tolist()
                        for b, stop in zip(done, stops):
                            finished.append(Path(frontier[b][1], frontier[b][2], end_logprob=stop))
                alive = [b for b, c in enumerate(frontier) if len(c[1]) < L]
                nodes = [Node(frontier[b][0], frontier[b][1], frontier[b][2], ns[b] + 1,
                              new[b] if ns[b] == 0 else torch.cat([stack[b, :, :, :ns[b]], new[b]], dim=2))
                         for b in alive]
                if len(alive) < len(frontier):
                    logp = logp[torch.tensor(alive, device=dev)] if alive else logp[:0]
        finished.sort(key=lambda p: -p.logprob)
        timing.count(answers=len(finished))
        return SearchResult("beam", prompt, board, finished[:keep], trace, words=bank.words)

    @timing.timed("sample answers")
    def sample(self, prompt: str, board: Board, n: int = 200, batch: int = 50,
               temperature: float = 1.0, seed: int = 0, case: str | None = None) -> SearchResult:
        """``n`` answers drawn at random, each token from the board-fitting tokens only.

        Draw probabilities are the model's (over fitting tokens only, renormalized, then sharpened
        or flattened by ``temperature``). Each draw records both its true log P and its log P of
        being drawn, so ``SearchResult.posterior()`` can importance-weight it back to the model's
        actual distribution over board-fitting answers. ``case`` as in ``beam_search``.
        """
        torch = self.torch
        gen = torch.Generator(device="cpu").manual_seed(seed)
        legal = self.legal_ids(board, case)
        L = len(" " + board.template)
        logp0, cache0 = self._start(prompt)
        filler = int(self.end_ids[0])
        paths: list[Path] = []
        for start in range(0, n, batch):
            bs = min(batch, n - start)
            with timing.span("copy the cache", draws=bs):
                cache = copy.deepcopy(cache0)
                if self.share_prompt:
                    share_prompt_cache(cache)
                cache.batch_repeat_interleave(bs)
            logp = logp0.expand(bs, -1)
            texts, steps, q, done = [""] * bs, [[] for _ in range(bs)], [0.0] * bs, [False] * bs
            for _ in range(L + 1):
                nxt = []
                with timing.span("draw one token each", steps=1, draws=bs):
                    for r in range(bs):
                        if done[r]:
                            nxt.append(filler)
                            continue
                        pos = len(texts[r])
                        if pos == L:
                            paths.append(Path(texts[r], steps[r], self._end_logprob(logp[r]), q[r]))
                            done[r] = True
                            nxt.append(filler)
                            continue
                        ids = legal[pos]
                        if len(ids) == 0:  # dead end: no token fits (rare); drop the draw
                            done[r] = True
                            nxt.append(filler)
                            continue
                        row = logp[r, ids]
                        qrow = torch.log_softmax(row / temperature, 0)
                        j = int(torch.multinomial(qrow.exp().cpu(), 1, generator=gen))
                        tid = int(ids[j])
                        s = self.token_text[tid]
                        steps[r].append(TokenStep(s, float(row[j]), float(torch.logsumexp(row, 0))))
                        q[r] += float(qrow[j])
                        texts[r] += s
                        nxt.append(tid)
                if all(done):
                    break
                logp, cache = self._step(torch.tensor(nxt, device=self.device), cache)
        return SearchResult("sample", prompt, board, paths, n_draws=n)
