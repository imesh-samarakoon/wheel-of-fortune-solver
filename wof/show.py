"""Printouts that show every step of how the solver gets from a board to letter probabilities.

Used by ``explore.py`` and ``play.py``. Nothing here calls the model: each function just formats
a result that ``wof.search`` or ``wof.calling`` already produced, so re-running one with different
display settings costs nothing.
"""

from __future__ import annotations

import math

from .board import LETTERS, Board, normalize
from .search import Path, SearchResult, TokenTable, show_token
from .posterior import AnswerPosterior
from .puzzles import Puzzle
from .term import rule as _rule


def print_puzzle(puzzle: Puzzle, board: Board, reveal_answer: bool = False) -> None:
    """The puzzle as the solver sees it: everything except the answer, which it never gets."""
    c = puzzle.clue
    _rule("THE PUZZLE" + (f"  ({puzzle.id})" if puzzle.id else ""))
    called = " ".join(sorted(board.called))
    pad = max(len(board.template), len(called), len(puzzle.answer))
    print(f"Category: {c.category}" + (f"   (aired {c.year})" if c.year else ""))
    if c.hint:
        print(f"Hint:     {c.hint}")
    if c.context:
        print(f"Context:  {c.context}")
    print(f"Board:    {board.template:<{pad}}   {board.n_hidden} hidden letter"
          f"{'s' * (board.n_hidden != 1)}, {len(board.words)} word{'s' * (len(board.words) != 1)}")
    if board.called:
        print(f"Called:   {called:<{pad}}   not in puzzle: {' '.join(sorted(board.absent)) or '-'}")
    answer = puzzle.answer if reveal_answer else "(hidden)"
    print(f"Solution: {answer:<{pad}}   never shown to the model")


def print_prompt(prompt: str) -> None:
    _rule(f"PROMPT  ({len(prompt)} characters) — the model continues this text after 'Answer:'")
    print(prompt)


def print_next_tokens(t: TokenTable) -> None:
    where = f"after 'Answer: {t.prefix}'" if t.prefix else "right after 'Answer:'"
    _rule(f"NEXT-TOKEN PREDICTION {where}")
    if t.ends_here:
        print("The answer already fills the board, so the only token that fits is a newline (stop).")
    print("The model's own top tokens (over its whole vocabulary). 'fits' = can be written on the board here:")
    print(f"  {'rank':>4}  {'token':<20} {'P':>8}  fits")
    for k, (s, p, ok) in enumerate(t.rows, 1):
        print(f"  {k:>4}  {show_token(s):<20} {p:>8.2%}  {'yes' if ok else ' - '}")
    print(f"\nTotal probability on tokens that fit the board: {t.fit_mass:.1%}. "
          f"The other {1 - t.fit_mass:.1%} is thrown away (wrong length, called letter, ...).")
    print("Top tokens among those that fit (P is still the model's own, not renormalized):")
    print("  " + "   ".join(f"{show_token(s)} {p:.2%}" for s, p in t.top_fitting[:10]))


def print_beam_trace(res: SearchResult, every: int = 1, top: int = 5) -> None:
    by_position = bool(res.trace) and "position" in res.trace[0]
    how = ("the partial answers at the lowest position get one more token, the rest wait" if by_position
           else "one token added per step")
    _rule(f"BEAM SEARCH TRACE  ({len(res.trace)} steps, {how})")
    if by_position:
        print("Position-synchronous: at each step the answers that have written the fewest board characters get\n"
              "one more token; answers are only ever compared with others at the same position. 'live' = every\n"
              "partial answer kept, at any position; the lines below are the ones just extended.")
    print("log P = the model's log-probability of the text so far (closer to 0 = more likely; -2.3 = 10%,\n"
          "-4.6 = 1%, -6.9 = 0.1%). 'grow' = still filling the board; 'full' = just filled it, finished on\n"
          "the next step once log P(stop here) is added; 'done' = finished. The same answer can show up twice\n"
          "when the model can spell it with different tokens ([␣Aff][leck] vs [␣Affleck]); those are summed.")
    L = len(" " + res.board.template)
    for t in res.trace[::every]:
        capped = f", {t['capped']} extensions skipped (first word already had its cap)" if t.get("capped") else ""
        at = f" (extending position {t['position']} of {L})" if by_position else ""
        print(f"\nstep {t['step']:>2}{at}: {t['n_live']} live, {t['n_finished']} finished{capped}")
        for text, lp in t["live"][:top]:
            print(f"   {'full' if len(text) == L else 'grow'}  {lp:8.2f}  {text!r}")
        for text, lp in t["finished"][:min(3, top)]:
            print(f"   done  {lp:8.2f}  {text!r}")


def path_tokens(p: Path) -> str:
    """ [ B] -4.21 · [urt] -0.05 · [ Lancaster] -0.30 · stop -0.02 """
    parts = [f"{show_token(s.text)} {s.logprob:.2f}" for s in p.steps]
    return " · ".join(parts + [f"stop {p.end_logprob:.2f}"])


def print_candidates(res: SearchResult, n: int = 15, token_detail: int = 5) -> None:
    """Every answer found, how the model scored it token by token, and the normalization."""
    post = res.posterior()
    logw = res.answer_logweights()
    total = sum(math.exp(w) for w in logw.values())
    by_answer: dict[str, Path] = {}
    for p in sorted(res.paths, key=lambda p: -p.logprob):
        by_answer.setdefault(p.answer, p)
    ranked = post.top(len(post))
    if res.method == "beam":
        _rule(f"CANDIDATE ANSWERS  ({len(post)} distinct, from {len(res.paths)} finished beams)")
        print("P(answer | prompt) = product of its tokens' probabilities (= exp of the summed log P), stop included.\n"
              "Normalizing over just these candidates gives P(answer | clue, board) — assuming the truth is\n"
              f"among them. These {len(post)} answers together hold {total:.4%} of the model's probability.\n")
        print(f"  {'#':>3}  {'log P':>7}  {'P(answer|prompt)':>16}  {'normalized':>10}  answer")
        for k, (a, p) in enumerate(ranked[:n], 1):
            print(f"  {k:>3}  {logw[a]:7.2f}  {math.exp(logw[a]):16.3e}  {p:10.2%}  {a}")
    else:
        _rule(f"SAMPLED ANSWERS  ({len(res.paths)} draws, {len(post)} distinct)")
        print("Each draw's weight = P(model writes it) / P(the sampler drew it). Answers drawn from low-probability\n"
              "regions get small weights; the normalized weight is the estimated P(answer | clue, board).\n"
              f"Effective sample size {res.effective_sample_size():.1f} of {len(res.paths)} "
              "(small = a few draws carry all the weight, so the estimate is noisy).\n")
        counts: dict[str, int] = {}
        for p in res.paths:
            counts[p.answer] = counts.get(p.answer, 0) + 1
        print(f"  {'#':>3}  {'draws':>5}  {'log P':>7}  {'normalized':>10}  answer")
        for k, (a, p) in enumerate(ranked[:n], 1):
            print(f"  {k:>3}  {counts[a]:>5}  {by_answer[a].logprob:7.2f}  {p:10.2%}  {a}")
    if len(post) > n:
        print(f"  ... and {len(post) - n} more")
    if token_detail:
        print(f"\nToken by token for the top {min(token_detail, len(ranked))} (each token's own log P | everything before it):")
        for a, _ in ranked[:token_detail]:
            print(f"  {a}\n      {path_tokens(by_answer[a])}")


def print_letter_probs(post: AnswerPosterior, truth: str | None = None) -> dict[str, float]:
    """P(letter is in the puzzle) for every uncalled letter, and how well those did if ``truth`` is known.

    Returns the scores (Brier, log loss) when ``truth`` is given.
    """
    pres = post.presence()
    cnt = post.expected_count()
    hidden_truth = {truth[i] for i in post.board.hidden_positions} if truth else set()
    _rule("LETTER PROBABILITIES  P(letter is in the puzzle) = sum of P(answer) over answers containing it")
    print(f"  {'letter':<6} {'P(in puzzle)':>12}  {'E[# times]':>10}  " + ("in truth" if truth else ""))
    for c, p in pres.items():
        bar = "█" * round(p * 20)
        mark = ("  yes" if c in hidden_truth else "   - ") if truth else ""
        print(f"  {c:<6} {p:>12.1%}  {cnt[c]:>10.2f}{mark}  {bar}")
    if not truth:
        return {}
    eps = 1e-6
    brier = sum((p - (c in hidden_truth)) ** 2 for c, p in pres.items()) / len(pres)
    logloss = -sum(math.log(max(eps, p if c in hidden_truth else 1 - p)) for c, p in pres.items()) / len(pres)
    print(f"\nScore vs. the truth over {len(pres)} letters: Brier {brier:.3f} (0 = perfect, 0.25 = always saying 50%), "
          f"log loss {logloss:.3f}")
    return {"brier": brier, "logloss": logloss}


def print_letter_breakdown(post: AnswerPosterior, letter: str, n: int = 10) -> None:
    """Which candidates put ``letter`` in the puzzle, and how much each contributes to its probability."""
    letter = letter.upper()
    hidden = post.board.hidden_positions
    rows = [(a, p) for a, p in post.top(len(post)) if any(a[i] == letter for i in hidden)]
    total = sum(p for _, p in rows)
    _rule(f"WHERE P({letter} in puzzle) = {total:.1%} COMES FROM  ({len(rows)} of {len(post)} candidates contain {letter})")
    run = 0.0
    for a, p in rows[:n]:
        run += p
        marked = "".join(c.lower() if (i in hidden and c == letter) else c for i, c in enumerate(a))
        print(f"  {p:7.2%}  (running {run:6.1%})  {marked}")
    if len(rows) > n:
        print(f"  ... {len(rows) - n} more, together {total - run:.2%}")


def print_truth_check(truth: Path, res: SearchResult) -> None:
    """Where the true answer sits: its own log P (forced) vs. what the search kept."""
    post = res.posterior()
    _rule("WHERE IS THE TRUE ANSWER?")
    print(f"truth    : {truth.answer}")
    print(f"tokens   : {path_tokens(truth)}")
    print(f"log P    : {truth.logprob:.2f}  (P = {math.exp(truth.logprob):.3e})")
    fit = [s.fit_logmass for s in truth.steps]
    if fit:
        print("fit mass : at each of its steps, the share of the model's probability on board-fitting tokens: "
              + ", ".join(f"{math.exp(x):.0%}" for x in fit))
    ranked = [a for a, _ in post.top(len(post))]
    if truth.answer in ranked:
        k = ranked.index(truth.answer) + 1
        print(f"found    : yes, rank {k} of {len(ranked)}, normalized P = {post.prob_of(truth.answer):.2%}")
    else:
        worst = min(p.logprob for p in res.paths) if res.paths else float("nan")
        best = max(p.logprob for p in res.paths) if res.paths else float("nan")
        print(f"found    : NO. The kept candidates' log P runs {best:.2f} (best) to {worst:.2f} (worst).")
        if truth.logprob > worst:
            print("           The truth scores better than some kept answers, so the search pruned it early: a prefix\n"
                  "           of it looked unlikely before its later tokens paid off. More beams would catch it.")
        else:
            print("           The truth scores worse than everything kept: the model genuinely prefers the others.")
        print("           Every letter probability above is computed as if the truth were impossible.")


def fill_lines(fill: dict | None, timing: bool = False) -> list[str]:
    """One line per board word ``LLMSolver.fill_slots`` filled on a turn (``info["fill"]``)."""
    if not fill:
        return []
    out = []
    for r in fill["slots"]:
        settled = ", ".join(f"{w} {p:.0%}" for _, w, p in r["locked"]) or "nothing else hidden"
        line = (f"word {r['word'] + 1} {r['pattern']} with the rest settled ({settled}): "
                f"{r['tried']} fill{'s' * (r['tried'] != 1)} scored")
        if r["best"]:
            answer, logprob = r["best"]
            ratio = math.exp(logprob - fill["top_logprob"])
            line += f", best {answer} ({ratio:.3g}x the search's top answer)"
        line += f", {len(r['added'])} added" if r["added"] else ", none good enough to add"
        out.append(line)
    why = {"unchanged": "unchanged since an earlier turn", "max_slots": "one word per turn (max_slots)",
           "too many words fit": "too many words still fit it to be worth a model pass each "
                                 "(FILL_MAX_WORDS); another revealed letter will cut that down",
           "no word fits": "nothing in the word list or the search fits it"}
    for r in fill.get("skipped", []):
        out.append(f"word {r['word'] + 1} {r['pattern']}: not filled, {why.get(r['reason'], r['reason'])}")
    if out and timing and "seconds" in fill:
        out[-1] += f"   ({fill['seconds']:.1f}s)"
    return out


def print_filled(fill, res: SearchResult, truth: str | None = None, n: int = 10) -> None:
    """``LLMSolver.fill_slots``' result: which board words it filled, and the new answers it kept."""
    _rule("FILLED WORDS (one open word filled from the word list, the rest of the phrase held fixed)")
    if not fill.slots:
        print("no board word qualified: every one has another hidden word below min_confidence "
              "(lower it to fill anyway)")
        return
    for r in fill.slots:
        settled = ", ".join(f"{w} {p:.0%}" for _, w, p in r["locked"]) or "nothing else hidden"
        print(f"word {r['word'] + 1}  {r['pattern']}   settled: {settled}   contexts: {' | '.join(r['contexts'])}")
        print(f"  {r['tried']} new answers scored" + (f", best {r['best'][0]} ({r['best'][1]:.2f})" if r["best"] else ""))
    best = max((p.logprob for p in res.paths), default=float("nan"))
    worst = min((p.logprob for p in res.paths), default=float("nan"))
    print(f"the search's own answers run {best:.2f} (best) to {worst:.2f} (worst); "
          f"{len(fill.paths)} fill{'s' * (len(fill.paths) != 1)} kept (within that range or better)")
    for p in fill.paths[:n]:
        mark = "   <- the true answer" if truth and p.answer == normalize(truth) else ""
        beats = "  (beats every answer the search found)" if p.logprob > best else ""
        print(f"  {p.logprob:8.2f}  {p.answer}{beats}{mark}")
    if truth:
        t = normalize(truth)
        found = any(p.answer == t for p in res.paths)
        made = any(p.answer == t for p in fill.paths)
        print("true answer: " + ("already found by the search" if found else
                                 "FOUND by filling a word" if made else "not found either way"))


def _share(x: float) -> str:
    """A share as a percentage that stays readable when it is tiny ("0.0057%", not "0%")."""
    x = min(max(x, 0.0), 1.0)
    for floor, fmt in ((0.095, "{:.0%}"), (0.0095, "{:.1%}"), (0.00095, "{:.2%}")):
        if x >= floor:
            return fmt.format(x)
    return f"{x:.4%}" if x >= 1e-6 else ("0%" if x == 0 else "under 0.0001%")


def print_coverage(beam: SearchResult, sample: SearchResult) -> None:
    """How much of the model's board-fitting probability the beam candidates hold (estimated by sampling)."""
    found = sum(math.exp(w) for w in beam.answer_logweights().values())
    z = sample.fit_mass_estimate()
    _rule("COVERAGE  how much of the model's board-fitting probability did the beams find?")
    print(f"beam candidates' total P(answer | prompt)            : {found:.3e}")
    print(f"sampling estimate of P(any board-fitting answer)     : {z:.3e}  (ESS {sample.effective_sample_size():.1f})")
    if z > 0:
        print(f"=> the beams cover roughly {_share(found / z)} of it, so renormalizing over them alone "
              f"is\n   overconfident. With few effective samples this is itself a noisy estimate.")


def compare_letters(columns: dict[str, AnswerPosterior | dict[str, float]], board: Board,
                    truth: str | None = None) -> None:
    """Side by side P(letter in puzzle) from several sources, plus each one's score if ``truth`` is known.

    Each column is a posterior (its ``presence()`` is used) or a ready {letter: P} dict
    (a baseline or a blend). Rows are sorted by the first column.
    """
    from .adjust import letter_scores

    names = list(columns)
    pres = {k: (v.presence() if isinstance(v, AnswerPosterior) else v) for k, v in columns.items()}
    hidden_truth = {truth[i] for i in board.hidden_positions} if truth else set()
    letters = [c for c in LETTERS if c not in board.called]
    letters.sort(key=lambda c: -pres[names[0]].get(c, 0))
    width = max(12, *(len(n) + 2 for n in names))
    _rule("P(letter in puzzle), side by side")
    print("  letter " + "".join(f"{n:>{width}}" for n in names) + ("   in truth" if truth else ""))
    for c in letters:
        mark = ("   yes" if c in hidden_truth else "    - ") if truth else ""
        print(f"  {c:<6} " + "".join(f"{pres[n].get(c, 0):>{width}.1%}" for n in names) + mark)
    if truth:
        scores = {n: letter_scores({c: pres[n].get(c, 0.0) for c in letters}, board, truth) for n in names}
        print("  " + "-" * (7 + width * len(names)))
        print("  Brier  " + "".join(f"{scores[n]['brier']:>{width}.3f}" for n in names))
        print("  logloss" + "".join(f"{scores[n]['logloss']:>{width}.3f}" for n in names))
        print("  (lower = better; Brier 0.25 = saying 50% for every letter)")


def print_hybrid(post: AnswerPosterior, info, n: int = 15) -> None:
    """Change 2: beam answers (exact) + sampled answers the beams missed (estimated)."""
    _rule("BEAMS + SAMPLES  every answer the beams found, plus sampled answers they missed")
    print(f"beam answers' total P(answer | prompt) (exact)      : {info.found_mass:.3e}")
    print(f"estimated P of every answer the beams missed       : {info.missed_mass:.3e}"
          f"   from {info.n_outside} of {info.n_draws} draws ({info.n_outside_answers} distinct answers,"
          f" effective sample size {info.outside_ess:.1f})")
    print(f"=> the beams cover about {_share(info.coverage)} of the model's board-fitting probability")
    if info.outside_ess and info.outside_ess < 10:
        print("   (few effective samples: the 'missed' part rests on a handful of draws; more samples sharpen it)")
    src = dict(zip(post.answers, post.sources))
    print(f"\n  {'#':>3}  {'normalized':>10}  {'from':<6}  answer")
    for k, (a, p) in enumerate(post.top(n), 1):
        print(f"  {k:>3}  {p:10.2%}  {src[a]:<6}  {a}")
    if len(post) > n:
        print(f"  ... and {len(post) - n} more")
    beam_share = sum(p for a, p in zip(post.answers, post.probs) if src[a] == "beam")
    print(f"\nbeam answers now hold {_share(beam_share)} of the normalized probability, sampled ones "
          f"{_share(1 - beam_share)} (before: 100% / 0%)")
    if info.outside_ess and info.outside_ess < 10:
        print("Read this as a warning about the beams, not as better letter probabilities: a couple of\n"
              "lucky draws can take over the estimate, and most sampled answers are junk that merely\n"
              "fits the board. The solver's own answer to thin coverage is the judge and fill_slots.")


# --- calling letters one at a time (wof.calling) ---------------------------------------------------

def _pct(p: float) -> str:
    return "  -  " if p is None or math.isnan(p) else f"{p:5.1%}" if p < 0.9995 else " 100%"


BAR_WIDTH = 20       # characters a bar is wide at 100%
_EIGHTHS = "▏▎▍▌▋▊▉"  # the partial blocks, so a bar is accurate to an eighth of a character


def bar(p: float, width: int = BAR_WIDTH) -> str:
    """A probability as a bar, ``width`` characters wide at 100%, padded to that width.

    Eye and number disagree about probabilities (is 29.8% twice 26.8%? it looks it, in a list), so
    every probability printed per turn gets one of these next to it, all on the same scale.
    """
    if math.isnan(p):
        return " " * width
    eighths = max(0, min(round(p * width * 8), width * 8))
    full, rest = divmod(int(eighths), 8)
    return ("█" * full + (_EIGHTHS[rest - 1] if rest else "")).ljust(width)


def _row(name: str, p: float, width: int, note: str = "") -> str:
    """ "   SMALL TALK        26.8%  █████▍   <- the true answer", with the columns lined up."""
    return f"   {name:<{width}}  {p:>6.1%}  {bar(p)}   {note}".rstrip()


UNKNOWN_ANSWER = "(none of these)"  # the judge's "the answer is none of the candidates" share


def print_turn_minimal(turn, mistakes: int) -> None:
    """One short line per turn: board, letters called so far, mistakes so far, and the decision.

    The default ``play.py`` output: everything ``print_turn`` shows in detail, trimmed to what's
    needed to follow a game without ``--verbose``. ``mistakes`` is the running count through this
    turn (a missed letter call or a wrong guess), kept by the caller across turns.
    """
    b = turn.board
    called = " ".join(sorted(b.called)) or "-"
    if turn.guess:
        decision = f"guesses {turn.guess}" + (" -- RIGHT, wins" if turn.guess_correct else " -- WRONG, ruled out")
    elif turn.called:
        decision = f"calls {turn.called}" + (f" -- found {turn.count}x" if turn.hit else " -- not in puzzle")
    elif b.solved:
        decision = "board solved"
    else:
        decision = "no letter left to call"
    print(f"turn {turn.number:>2}  {b.template}  called: {called:<20}  {decision} (mistakes so far: {mistakes})")


def print_turn(turn, n_answers: int = 5, n_letters: int = 8, timing: bool = False) -> None:
    """One turn of a game: the board, the solver's top answers, its letter probabilities, the call.

    Four blocks, in the order the turn happens: what it is looking at, the answers it believes in,
    what those say about each letter, and what it does about it. Every probability is printed in the
    same column with a bar on the same scale, so a turn can be read down the page.

    ``timing``: also show how long the turn and its slower steps took (``config.TIMING``). Off,
    because a turn's wall time only matters when you're working on speed, and it is the one number
    that changes when nothing else about the turn did.
    """
    b = turn.board
    _rule(f"TURN {turn.number}")
    called = " ".join(sorted(b.called))
    pad = max(len(b.template), len(called))
    print(f"Board:   {b.template:<{pad}}   {b.n_hidden} letter{'s' * (b.n_hidden != 1)} hidden")
    if b.called:
        print(f"Called:  {called:<{pad}}   not in puzzle: {' '.join(sorted(b.absent)) or '-'}")

    # --- the answers it believes in
    shown = list(turn.top[:n_answers])
    truth = turn.top[turn.truth_rank - 1][0] if turn.truth_rank and turn.truth_rank <= len(shown) else None
    rows = shown + ([(UNKNOWN_ANSWER, turn.p_unknown)] if turn.p_unknown > 0.005 else [])
    width = max([len(a) for a, _ in rows] + [len(UNKNOWN_ANSWER)])
    bits = max(turn.entropy_bits, 0.0) + 0.0  # + 0.0: one candidate gives -0.0, which prints as "-0.00"
    about = [f"{turn.n_candidates} candidate{'s' * (turn.n_candidates != 1)}", f"{bits:.2f} bits"]
    if turn.info.get("carried"):
        about.append(f"{len(turn.info['carried'])} carried over from last turn")
    if turn.info.get("filled"):
        about.append(f"{len(turn.info['filled'])} found by filling a word")
    if "coverage" in turn.info:
        about.append(f"beams cover ~{turn.info['coverage']:.0%} of the model's probability")
    if "reused" in turn.info:
        about.append("no new model run: the same board as last turn, minus the wrong guess")
    if timing and "seconds" in turn.info:
        about.append(f"{turn.info['seconds']:.1f}s")
    print(f"\nModel's top answers, and probabilities:   ({', '.join(about)})")
    if not rows:
        print("   (the search found nothing that fits the board)")
    for a, p in rows:
        print(_row(a, p, width, "<- the true answer" if a == truth else ""))
    if truth is None:
        where = ("not among the candidates" if turn.truth_rank is None
                 else f"rank {turn.truth_rank}, at {turn.p_truth:.1%}")
        if "truth_logprob" in turn.info and "top_logprob" in turn.info:
            ratio = math.exp(turn.info["truth_logprob"] - turn.info["top_logprob"])
            where += f"; scored on its own the model rates it {ratio:.3g}x the top answer"
        print(f"   the true answer is {where}")
    for line in fill_lines(turn.info.get("fill"), timing):
        print(f"   filled: {line}")

    # --- what a second model thinks of them
    judge = turn.info.get("judge")
    if judge:
        head = (f"\nAnswer judge ({judge['name']}):   P(none of these) {judge['prior_unknown']:.0%}"
                f" -> {judge['unknown']:.0%}, a real answer rates {judge.get('real_rate', math.nan):.2f}")
        print(head + (f", {judge['seconds']:.1f}s" if timing else ""))
        for a, p in turn.top[:n_answers]:
            q = judge["scores"].get(a)
            if q is not None:
                print(f"   {a:<{width}}  {q:>6.1%} real   {judge['before'].get(a, 0.0):>6.1%} -> {p:>6.1%}")
        if judge.get("truth_score") is not None:
            print(f"   the true answer is judged {judge['truth_score']:.0%} real")

    # --- what that says about each letter
    letters = list(turn.presence.items())[:n_letters]
    if letters and not b.solved:
        print("\nLetter probabilities:")
        for c, p in letters:
            print(_row(c, p, width))

    # --- and what it does about it
    print("\nDecision: ", end="")
    if turn.guess:
        print(f"solves with {turn.guess}")
    elif turn.called:
        print(f"calls {turn.called}")
    elif b.solved:
        print("nothing left to call, the board is full")
    else:
        print("no letter left to call")
    if not math.isnan(turn.signal) and not b.solved:
        print(f"   Sureness: solve signal {turn.signal:.3f}   (lower = surer; it guesses at or below"
              f" the threshold)")
    if turn.held_back:
        print(f"   Held back: sure enough to guess, but the top answer is only {turn.p_top:.0%} likely"
              f" (none of these: {turn.p_unknown:.0%}), so it calls a letter instead")
    if turn.called:
        print(f"   Expected: {turn.expected_called:.2f} occurrence{'s' * (turn.expected_called != 1)}"
              f"   ({turn.p_called:.1%} to be in the puzzle)")
        print("   Reality:  " + (f"appears {turn.count}x" if turn.hit else "NOT in the puzzle"))
    if turn.guess:
        print("   Reality:  " + ("RIGHT, it wins" if turn.guess_correct
                                 else "WRONG: ruled out for the rest of the game, no letter this turn"))


def print_game(game) -> None:
    """The whole game as one table, then when it got it right and how sure it was along the way."""
    _rule(f"GAME SUMMARY   {game.answer}   ({len(game.calls)} letters called: {game.hits} in the puzzle, "
          f"{game.misses} not; {len(game.guesses)} solve attempt(s); stopped: {game.stopped})")
    width = max(len(game.answer), 12)
    judged = any("judge" in t.info or t.p_unknown > 0 for t in game.turns)
    print("  signal = the solve signal (lower = surer); guess = solved instead of calling a letter: WIN or wrong"
          + ("\n  none = P(the answer is none of the candidates), after the answer judge" if judged else ""))
    print(f"  {'turn':>4}  {'board':<{width}}  {'cands':>5}  {'most likely answer':<{width}}  {'P(top)':>6}  "
          + (f"{'none':>6}  " if judged else "")
          + f"{'right':>5}  {'P(truth)':>8}  {'rank':>4}  {'Brier':>5}  {'signal':>6}  {'guess':>5}   call")
    for t in game.turns:
        call = ""
        if t.called:
            call = f"{t.called} ({t.p_called:.0%}) " + (f"x{t.count}" if t.hit else "miss")
        print(f"  {t.number:>4}  {t.board.template:<{width}}  {t.n_candidates:>5}  {(t.top_answer or '-'):<{width}}  "
              f"{_pct(t.p_top):>6}  "
              + (f"{_pct(t.p_unknown if not t.board.solved else math.nan):>6}  " if judged else "")
              + f"{'yes' if t.top_correct else '-':>5}  {_pct(t.p_truth):>8}  "
              f"{(t.truth_rank or '-'):>4}  {t.scores.get('brier', math.nan):5.3f}  {t.signal:6.3f}  "
              f"{('WIN' if t.guess_correct else 'wrong') if t.guess else '':>5}   {call}")
    print()
    won = game.won_by_guess
    if won is not None or game.guesses:
        print("solved by guessing               : "
              + ("no" if won is None else
                 f"turn {won.number} ({won.letters_before} letters called, {won.n_hidden} letters still hidden)"))
        print(f"wrong guesses                    : {len(game.wrong_guesses)}"
              + (f" ({', '.join(game.wrong_guesses)})" if game.wrong_guesses else ""))
    found = game.first_found()
    print("truth first among the candidates : "
          + ("never" if found is None else f"turn {found} ({game.turn(found).letters_before} letters called)"))
    right = game.right_from()
    print("top answer right for good from   : "
          + ("never" if right is None else
             f"turn {right} ({game.turn(right).letters_before} letters called, "
             f"{game.turn(right).n_hidden} letters still hidden)"))
    for m in game.milestones():
        if m.turn is None:
            print(f"first >= {m.level:.0%} sure on one answer : never")
        else:
            print(f"first >= {m.level:.0%} sure on one answer : turn {m.turn} ({m.hidden_left} letters still hidden): "
                  f"{m.answer}  ({'right' if m.correct else 'WRONG'})")
    sure_wrong = game.wrong_and_sure(0.9)
    if sure_wrong:
        print(f"turns >= 90% sure of a WRONG answer: {', '.join(str(t.number) for t in sure_wrong)}")
    p, hit = game.call_calibration()
    if not math.isnan(p):
        print(f"letters it called: it gave them {p:.0%} on average to be in the puzzle; {hit:.0%} were")


def print_letter_history(game, letters: str | None = None) -> None:
    """P(letter in puzzle) for each letter, turn by turn: how every letter's probability moved.

    A cell is blank once the letter has been called; the call itself shows as [x2] (found twice)
    or [ - ] (not in the puzzle). Letters default to every letter that ever had at least 5%.
    """
    turns = game.turns
    if letters is None:
        letters = "".join(c for c in LETTERS if any(t.presence.get(c, 0) >= 0.05 for t in turns)
                          or c in game.letters_called)
    truth_letters = set(game.answer)
    _rule("P(LETTER IN PUZZLE), TURN BY TURN   [xN] = called here and found N times, [ - ] = called, not there")
    print("  letter  in truth  " + "".join(f"{t.number:>6}" for t in turns))
    for c in letters:
        cells = []
        for t in turns:
            if t.called == c:
                cells.append(f"  [x{t.count}]" if t.hit else "  [ - ]")
            elif c in t.board.called:
                cells.append(" " * 6)
            else:
                cells.append(f"{_pct(t.presence.get(c, 0.0)):>6}")
        print(f"  {c:<6}  {'yes' if c in truth_letters else ' - ':>8}  " + "".join(cells))


# --- where the seconds went (wof.timing) ----------------------------------------------------------

def _secs(seconds: float, width: int = 0) -> str:
    text = f"{seconds:.2f}s" if seconds < 10 else f"{seconds:.1f}s" if seconds < 1000 else f"{seconds:.0f}s"
    return f"{text:>{width}}" if width else text


def _units(span) -> str:
    """A step's counters as text: ``212 passes, 1,840 rows``."""
    return ", ".join(f"{v:,.0f} {k}" if v == int(v) else f"{v:,.1f} {k}" for k, v in span.units.items())


def timing_table(span, depth: int | None = None, min_seconds: float = 0.0,
                 total: float | None = None) -> list[str]:
    """One line per step of a span tree: calls, total, its own share, and what it counted."""
    rows = [(d, s) for d, s in span.rows(depth) if s.total >= min_seconds]
    total = span.total if total is None else total
    width = max((2 * d + len(s.name) for d, s in rows), default=4)
    out = [f"  {'step':<{width}}  {'calls':>6}  {'total':>8}  {'self':>8}  {'share':>5}  {'each':>8}   counted"]
    for d, s in rows:
        share = f"{s.total / total:.0%}" if total > 0 else "-"
        out.append(f"  {'  ' * d + s.name:<{width}}  {s.calls:>6}  {_secs(s.total, 8)}  "
                   f"{_secs(s.self_seconds, 8)}  {share:>5}  "
                   f"{_secs(s.total / s.calls, 8) if s.calls else '':>8}   {_units(s)}")
    return out


def print_timing(timer=None, *, since: int = 0, depth: int | None = None, label: str = "",
                 min_seconds: float = 0.0, setup: bool = True) -> None:
    """Where the seconds went: a line per turn, then every step of every turn added up.

    ``since``: ignore the laps before this one (``len(timer.laps)`` taken before a game started, so
    a batch can report one puzzle at a time). ``depth``: how many levels of the step tree to print
    (``None`` = all). ``min_seconds``: leave out steps faster than this. ``setup``: also print the
    one-off steps timed outside any turn (loading the model, reading the puzzles).
    """
    from . import timing

    timer = timer or timing.TIMER
    laps = timer.turns(since)
    if not laps:
        print("\nnothing was timed: switch timing on with TIMING = True in config.py "
              "(or wof.timing.enable()).")
        return
    total = sum(lap.total for lap in laps)
    _rule(f"TIMING   {label + '   ' if label else ''}{len(laps)} turn{'s' * (len(laps) != 1)}, "
          f"{_secs(total)} in all")
    per_turn = sorted(lap.total for lap in laps)
    whole = timing.merge(laps, "turn")
    model = whole.everywhere("forward")
    print(f"  {_secs(total / len(laps))} a turn on average, slowest {_secs(per_turn[-1])}, "
          f"fastest {_secs(per_turn[0])}.  A contestant on the show calls a letter in about 3-5s.")
    if model.calls:
        print(f"  the model itself ran {_secs(model.total)} of that ({model.total / total:.0%}), in "
              f"{model.units.get('passes', 0):,.0f} forward passes of {model.units.get('rows', 0):,.0f} rows "
              f"({1000 * model.total / model.calls:.0f}ms a pass); the other {_secs(total - model.total)} "
              f"is everything around them.")

    print("\n  per turn   (its steps, biggest first, while they are worth 2% of the turn)")
    width = max(len(lap.note) for lap in laps)
    for lap in laps:
        steps = sorted(lap.children.values(), key=lambda s: -s.total)
        worth = " · ".join(f"{s.name} {_secs(s.total)}" for s in steps[:8]
                           if s.total >= 0.02 * lap.total)
        print(f"  {lap.name:<8} {lap.note:<{width}}  {_secs(lap.total, 8)}   {worth}")

    print(f"\n  every step, all {len(laps)} turn{'s' * (len(laps) != 1)} added up"
          + (f" (steps under {min_seconds:g}s left out)" if min_seconds else ""))
    for line in timing_table(whole, depth, min_seconds):
        print(line)

    one_off = timer.setup()
    if setup and one_off is not None and one_off.total > 0:
        print(f"\n  one-off, before the first turn ({_secs(one_off.total)}; not counted above)")
        for line in timing_table(one_off, depth, min_seconds):
            print(line)
