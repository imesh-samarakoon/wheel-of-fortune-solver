"""Play a puzzle and watch the solver work through it, one letter at a time.

    python play.py                          a puzzle at random from the bundled 100
    python play.py 42                       puzzle 42
    python play.py "DOUBLE DUTCH"           the first bundled puzzle whose answer contains this
    python play.py --list                   every bundled puzzle, as a board (no spoilers)
    python play.py --new                    type in your own puzzle
    python play.py --answer "A WISH COME TRUE" --category PHRASE
    python play.py --called RSTLNE          start from a board that already shows R S T L N E
    python play.py --batch 10               play ten puzzles: a row each, then the averages
                                             (the same table --compare prints)
    python play.py --verbose                every answer and letter probability, with timing
    python play.py --no-judge               play without the answer judge
    python play.py --no-fill                skip the fill-one-word pass
    python play.py --compare                play it twice -- baseline, then the fill-one-word
                                             approach -- and compare turns, mistakes, seconds/turn
                                             (with an answer judge configured, four times instead:
                                             no fill/judge, fill only, judge only, fill and judge)
    python play.py --batch 10 --compare      the comparison, averaged over ten puzzles
    python play.py --batch 10 --timing       the same, plus where the turns spent their time
                                             (share and seconds/turn per step); works with --compare too

By default each turn prints one line: the board, the letters called so far, how many mistakes
have been made, and what the solver did about it. `--verbose` shows the full picture instead --
what the solver believes, why, and how long each step took -- and `--quiet` goes the other way,
one line for the whole game. `--compare` is for measuring the effect of the fill-one-word pass and
the answer judge: it plays the same puzzle(s) under each combination and prints one row per
combination, averaged if there's more than one puzzle (pair it with `--batch` for that); with no
answer judge configured (the default -- see config.USE_JUDGE), there's nothing for the judge to
add, so it only compares baseline against the fill approach. Add `--timing` to break each
configuration's turns down by step, so you can see what's actually costing the seconds, not just
how many of them there are. A `--batch` of more than one puzzle prints that same table
-- a row per puzzle, then the averages, then (with `--timing`) the breakdown -- for the one solver
version config.py describes, never a transcript per puzzle. Settings (model, search width, which letter policy, whether the
answer judge is on) all live in config.py — `python config.py` prints them and checks your setup.
"""

from __future__ import annotations

import argparse
import sys
import time

import config


def check_install() -> None:
    """Fail early and helpfully, rather than with an ImportError mid-game."""
    import importlib.util

    missing = [m for m in ("torch", "transformers") if importlib.util.find_spec(m) is None]
    if missing:
        sys.exit(f"{' and '.join(missing)} not installed, and the solver needs a language model.\n"
                 f"  pip install -r requirements.txt\n"
                 f"Or run `python config.py`: it checks the whole setup and offers to install the\n"
                 f"packages, download the model and take an API key for the answer judge.")


def list_puzzles(puzzles, answers: bool = False) -> None:
    print(f"\n{len(puzzles.play)} puzzles. Play one with:  python play.py <number>\n")
    width = max(len(p.clue.category) for p in puzzles.play)
    for i, p in enumerate(puzzles.play, 1):
        board = p.board().template
        hint = f"   hint: {p.clue.hint}" if p.clue.hint else ""
        print(f"  {i:>3}.  {p.clue.category:<{width}}  {p.answer if answers else board}"
              f"   ({sum(c.isalpha() for c in p.answer)} letters){hint}")
    print(f"\n{puzzles.note}\n")


def ask_for_puzzle():
    """--new: ask for a category and an answer at the prompt."""
    from wof.puzzles import from_text

    print("\nType in your own puzzle. The solver is told the category, never the answer.\n")
    cats = list(config.puzzles().categories())
    print("categories the bundled examples cover (anything else is fine too, the model just gets")
    print(f"fewer worked examples of it): {', '.join(cats)}\n")
    category = input("category  (e.g. PHRASE): ").strip() or "PHRASE"
    answer = input("answer    (e.g. A WISH COME TRUE): ").strip()
    hint = input("hint      (optional, Enter to skip): ").strip()
    return from_text(answer, category, hint)


def play_one(puzzle, solver, puzzles, args, judge, vocab, label: str = "") -> dict:
    """Play one puzzle and print it per ``args``; returns a stats row for ``--compare`` to average:
    ``turns``, ``mistakes``, ``seconds_per_turn``, ``won``.
    """
    from wof import show, term, timing
    from wof.calling import game_summary, play_letters

    since = len(timing.TIMER.laps)  # this puzzle's turns start here, so its report covers only them
    board = puzzle.board(args.called)
    if args.verbose:
        show.print_puzzle(puzzle, board, reveal_answer=True)
    examples = config.prompt_examples(puzzle, puzzles.examples)
    look = config.turn_solver(solver, puzzle, examples, judge=judge, vocab=vocab,
                              truth=puzzle.answer if args.score_truth else None)
    t0 = time.time()
    mistakes = 0

    # A turn is seconds to minutes of the model with nothing on screen, so the wait gets the same
    # loading icon as everything else (wof/term.py). It erases itself before the turn is printed,
    # and says nothing at all when output isn't going to a terminal.
    spin = term.Spinner(f"turn 1: the model is reading {board.template}")

    def advance_spinner(turn):
        if turn.guess_correct or turn.board.solved:
            return  # the game ended on this turn, so don't announce a turn that never comes
        next_board = turn.board.reveal(turn.called, puzzle.answer) if turn.called else turn.board
        spin.label = f"turn {turn.number + 1}: the model is reading {next_board.template}"
        spin.start()

    def on_turn(turn):
        spin.stop()
        show.print_turn(turn, timing=config.TIMING)
        advance_spinner(turn)

    def on_turn_minimal(turn):
        nonlocal mistakes
        spin.stop()
        if (turn.called and not turn.hit) or (turn.guess and not turn.guess_correct):
            mistakes += 1
        show.print_turn_minimal(turn, mistakes)
        advance_spinner(turn)

    if args.quiet:  # one line per game, so one spinner for the whole game
        spin.label = f"{label}{puzzle.answer} [{puzzle.clue.category}]: playing"
        callback = None
    else:
        callback = on_turn if args.verbose else on_turn_minimal
    spin.start()
    try:
        game = play_letters(puzzle.answer, look, start=board, on_turn=callback, **config.play_kwargs())
    finally:
        spin.stop()

    turns = len(game.turns)
    total_mistakes = game.misses + len(game.wrong_guesses)
    elapsed = time.time() - t0
    avg_seconds = elapsed / turns if turns else 0.0
    won = game_summary(game)["won"]

    if getattr(args, "silent", False):  # a caller (--compare's table) wants the numbers, not a line
        pass
    elif args.quiet:
        r = game_summary(game)
        right = "never" if r["right"] is None else f"after {r['right']} letters"
        print(f"  {label}{puzzle.answer:<32} [{puzzle.clue.category}] "
              f"{r['letters']} letters, {r['misses']} missed, right {right}, "
              f"{'solved by guessing' if r['won'] else 'no winning guess'}, "
              f"{r['wrong_guesses']} wrong guess(es)  ({elapsed:.0f}s)", flush=True)
    elif args.verbose:
        show.print_game(game)
        if judge is not None and config.judge_applies(puzzle.clue.category) and hasattr(judge, "stats"):
            s = judge.stats
            print(f"\nanswer judge: {s.questions} question(s) asked, {s.cache_hits} answered from the "
                  f"cache, {s.requests} request(s), {s.seconds:.1f}s waiting")
        print(f"\ntotal {elapsed:.0f}s")
        if config.TIMING:
            show.print_timing(since=since, label=puzzle.answer, depth=config.TIMING_DEPTH,
                              min_seconds=config.TIMING_MIN_SECONDS)
    else:
        status = "Solved" if won else "Not solved"
        print(f"{label}{status} in {turns} turn{'s' * (turns != 1)}, with {total_mistakes} "
              f"mistake{'s' * (total_mistakes != 1)}. Took {avg_seconds:.1f}s per turn")

    return {"turns": turns, "mistakes": total_mistakes, "seconds_per_turn": avg_seconds, "won": won}


# name, (fill on?, judge on?) -- what `--compare` runs each chosen puzzle through, in this order
COMPARE_RUNS = (
    ("no fill, no judge", False, False),
    ("fill only", True, False),
    ("judge only", False, True),
    ("fill + judge", True, True),
)

# Without a judge, "judge only" and "fill + judge" would just repeat the first two rows, so
# --compare drops to this pair instead: the baseline against the fill-one-word pass alone.
NO_JUDGE_COMPARE_RUNS = (
    ("baseline", False, False),
    ("fill approach", True, False),
)


def _row(*cells: tuple[str, int]) -> str:
    """Left-justify every cell to its column's width and join with two spaces, so a header and
    the rows under it always start each column at the same character offset."""
    return "  ".join(f"{text:<{width}}" for text, width in cells)


def _many_widths(chosen, runs=None) -> tuple[int, int, int]:
    """(puzzle, category, solver version) column widths for the many-puzzle table: wide enough
    for the longest answer/category/configuration name, or the header, whichever is wider.
    ``runs=None`` (a ``--batch`` of one solver version): no version column, width 0."""
    return (max(len("puzzle"), max(len(p.answer) for p in chosen)),
            max(len("category"), max(len(p.clue.category) for p in chosen)),
            max(len("solver version"), max(len(name) for name, _, _ in runs)) if runs else 0)


def _print_many_header(widths: tuple[int, int, int]) -> None:
    puzzle_w, category_w, name_w = widths
    cells = [("puzzle", puzzle_w), ("category", category_w)]
    if name_w:
        cells.append(("solver version", name_w))
    print(_row(*cells, ("turns", 5), ("mistakes", 8), ("sec/turn", 8)))


def _format_many_row(puzzle, name: str | None, result: dict, widths: tuple[int, int, int]) -> str:
    """One puzzle's row; ``name=None`` leaves the solver-version column out (as in the header)."""
    puzzle_w, category_w, name_w = widths
    cells = [(puzzle.answer, puzzle_w), (puzzle.clue.category, category_w)]
    if name is not None:
        cells.append((name, name_w))
    return _row(*cells, (str(result["turns"]), 5), (str(result["mistakes"]), 8),
                (f"{result['seconds_per_turn']:.1f}", 8))


def _print_summary_table(rows: list[tuple[str | None, list[dict]]]) -> None:
    """The final table a ``--compare`` or a ``--batch`` ends with: one row per solver version,
    averaged over however many puzzles were played under it. A version named ``None`` (a
    ``--batch`` plays only one) gets no name column."""
    named = any(name is not None for name, _ in rows)
    name_width = max(len("solver version"), max(len(name or "") for name, _ in rows))
    print()
    print(_row(*([("solver version", name_width)] if named else []),
               ("turns", 6), ("mistakes", 9), ("sec/turn", 9), ("solved", 6)))
    for name, results in rows:
        n = len(results)
        avg_turns = sum(r["turns"] for r in results) / n
        avg_mistakes = sum(r["mistakes"] for r in results) / n
        avg_seconds = sum(r["seconds_per_turn"] for r in results) / n
        solved = sum(r["won"] for r in results)
        print(_row(*([(name or "", name_width)] if named else []),
                   (f"{avg_turns:.1f}", 6), (f"{avg_mistakes:.1f}", 9),
                   (f"{avg_seconds:.1f}", 9), (f"{solved}/{n}", 6)))
    print()


def _warn_if_no_judge() -> None:
    if config.make_judge(quiet=True) is None:
        print("note: no answer judge available (see `python config.py`), so --compare only plays\n"
              "      baseline vs. the fill approach below -- there's no judge to compare.\n")


def _timing_breakdown(ranges: list[tuple[int, int]]):
    """The turns played in these lap-index ranges of ``wof.timing.TIMER``, merged into one step
    tree: ``(how many turns, the merged tree, or None if timing was off)``.

    Index ranges rather than one ``since`` because ``_compare_many`` plays one configuration's
    puzzles with every other configuration's turns interleaved between them (puzzle ascending,
    then configuration), so one configuration's laps aren't contiguous in ``TIMER.laps``.
    """
    from wof import timing

    laps = [lap for since, until in ranges for lap in timing.TIMER.laps[since:until]]
    return len(laps), (timing.merge(laps, "turn") if laps else None)


def _print_compare_timing(name: str, n_turns: int, span) -> None:
    """--compare --timing: one configuration's step breakdown -- share of the turn and average
    seconds/turn for each step, as deep as ``config.TIMING_DEPTH`` and down to
    ``config.TIMING_MIN_SECONDS``, same as ``wof.show.print_timing``'s own table.
    """
    if not n_turns or span is None:
        print(f"{name}: nothing timed (switch it on with --timing)")
        return
    total = span.total
    rows = [(d, s) for d, s in span.rows(config.TIMING_DEPTH) if s.total >= config.TIMING_MIN_SECONDS][1:]
    width = max((2 * d + len(s.name) for d, s in rows), default=4)
    width = max(width, len("step"))
    print(f"{name}  ({n_turns} turn{'s' * (n_turns != 1)}, {total / n_turns:.2f}s/turn average)")
    print(_row(("step", width), ("share", 5), ("sec/turn", 8)))
    for d, s in rows:
        share = f"{s.total / total:.0%}" if total > 0 else "-"
        print(_row(("  " * d + s.name, width), (share, 5), (f"{s.total / n_turns:.2f}", 8)))


def compare_runs(chosen, puzzles, args) -> None:
    """--compare: play every puzzle in ``chosen`` once per row of ``COMPARE_RUNS``, then print a
    table averaging turns, mistakes and seconds/turn over each row.

    One model, judge and fill vocabulary, loaded once and reused across all 4 configurations --
    ``config.FILL_SLOTS`` is flipped between runs since ``config.turn_solver`` reads it to decide
    whether to build the fill pass.

    One puzzle gets the full turn-by-turn transcript under each configuration's own heading
    (``_compare_single``); several get one table instead, a row per puzzle per configuration
    (``_compare_many``) -- a full transcript for each would be most of a screen per puzzle, which
    doesn't scale. ``--timing`` (``config.TIMING`` on) also has each return a per-configuration
    step breakdown, printed after the summary table -- where a turn's seconds went, not just how
    many of them there were.

    With no answer judge available, ``judge`` is ``None`` and there's nothing for "judge only" or
    "fill + judge" to show beyond the first two rows, so this runs ``NO_JUDGE_COMPARE_RUNS``
    instead -- baseline against the fill approach alone.
    """
    from wof import term

    _warn_if_no_judge()
    solver = config.load_model(verbose=args.verbose)
    judge = config.make_judge(quiet=True)
    runs = COMPARE_RUNS if judge is not None else NO_JUDGE_COMPARE_RUNS
    with term.spinner("reading the word list for the fill-one-word pass"):
        vocab = config.fill_vocab(puzzles.examples)
    fill_before = config.FILL_SLOTS
    try:
        if len(chosen) == 1:
            rows, timings = _compare_single(chosen[0], solver, puzzles, args, judge, vocab, runs)
        else:
            rows, timings = _compare_many(chosen, solver, puzzles, args, judge, vocab, runs)
    finally:
        config.FILL_SLOTS = fill_before
    _print_summary_table(rows)
    if config.TIMING:
        print("TIMING -- where each configuration's turns spent their time\n")
        for i, (name, _, _) in enumerate(runs):
            if i:
                print()
            n_turns, span = timings[name]
            _print_compare_timing(name, n_turns, span)
        print()


def _compare_single(puzzle, solver, puzzles, args, judge, vocab, runs):
    """One puzzle: the ordinary turn-by-turn transcript under each configuration's own heading.

    Returns ``(rows, timings)`` -- ``rows`` for ``_print_summary_table``, ``timings`` (name ->
    ``_timing_breakdown`` result) for ``--timing``.
    """
    from wof import timing

    transcript_args = argparse.Namespace(**{**vars(args), "quiet": False, "verbose": False})
    rows = []
    timings = {}
    for i, (name, fill_on, judge_on) in enumerate(runs):
        if i:
            print()
        print(f"{name}:")
        config.FILL_SLOTS = fill_on
        since = len(timing.TIMER.laps)
        result = play_one(puzzle, solver, puzzles, transcript_args,
                          judge if judge_on else None, vocab if fill_on else None)
        rows.append((name, [result]))
        timings[name] = _timing_breakdown([(since, len(timing.TIMER.laps))])
    return rows, timings


def _compare_many(chosen, solver, puzzles, args, judge, vocab, runs):
    """Several puzzles, serial: one table, a row per puzzle per configuration, puzzle ascending,
    then configuration in ``runs`` order -- each row prints as soon as that puzzle finishes
    that configuration, so the table fills in as the games are played rather than all at once at
    the end.

    Returns ``(rows, timings)``, as ``_compare_single``.
    """
    from wof import timing

    widths = _many_widths(chosen, runs)
    _print_many_header(widths)
    silent_args = argparse.Namespace(**{**vars(args), "quiet": True, "verbose": False, "silent": True})
    per_config: dict[str, list[dict]] = {name: [] for name, _, _ in runs}
    ranges: dict[str, list[tuple[int, int]]] = {name: [] for name, _, _ in runs}
    n = len(chosen)
    for k, puzzle in enumerate(chosen, 1):
        for name, fill_on, judge_on in runs:
            config.FILL_SLOTS = fill_on
            label = f"{k:>3}/{n}  "
            since = len(timing.TIMER.laps)
            result = play_one(puzzle, solver, puzzles, silent_args,
                              judge if judge_on else None, vocab if fill_on else None, label)
            per_config[name].append(result)
            ranges[name].append((since, len(timing.TIMER.laps)))
            print(_format_many_row(puzzle, name, result, widths))
    rows = [(name, per_config[name]) for name, _, _ in runs]
    timings = {name: _timing_breakdown(ranges[name]) for name, _, _ in runs}
    return rows, timings


def batch_run(chosen, puzzles, args) -> None:
    """``--batch N`` (more than one puzzle): play each once, printing what ``--compare`` prints for
    many puzzles -- a row per puzzle as it finishes, then the averages (turns, mistakes,
    seconds/turn, how many were solved), then with ``--timing`` where the turns' seconds went --
    for the one solver version ``config.py`` describes instead of several.

    Never a full transcript per puzzle, whatever ``--verbose``/``--quiet`` say (``--verbose`` only
    changes how the model's loading is reported, as it does for ``--compare``): a transcript
    each would be most of a screen per puzzle, and the table is what a batch is for.
    """
    from wof import term, timing

    solver = config.load_model(verbose=args.verbose)
    judge = config.make_judge()
    vocab = None
    if config.FILL_SLOTS:
        with term.spinner("reading the word list for the fill-one-word pass"):
            vocab = config.fill_vocab(puzzles.examples)
    widths = _many_widths(chosen)
    _print_many_header(widths)
    silent_args = argparse.Namespace(**{**vars(args), "quiet": True, "verbose": False, "silent": True})
    results: list[dict] = []
    ranges: list[tuple[int, int]] = []
    for k, puzzle in enumerate(chosen, 1):
        since = len(timing.TIMER.laps)
        result = play_one(puzzle, solver, puzzles, silent_args, judge, vocab, f"{k:>3}/{len(chosen)}  ")
        results.append(result)
        ranges.append((since, len(timing.TIMER.laps)))
        print(_format_many_row(puzzle, None, result, widths))  # as soon as it finishes
    _print_summary_table([(None, results)])
    if config.TIMING:
        print("TIMING -- where the turns spent their time\n")
        n_turns, span = _timing_breakdown(ranges)
        _print_compare_timing(f"{len(chosen)} puzzles", n_turns, span)
        print()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n".join(__doc__.splitlines()[2:]))
    ap.add_argument("puzzle", nargs="?", default=None,
                    help="a bundled puzzle: its number, or part of its answer. Default: one at random")
    ap.add_argument("--list", action="store_true", help="list the bundled puzzles and exit")
    ap.add_argument("--answers", action="store_true", help="with --list, show the answers too")
    ap.add_argument("--new", action="store_true", help="type in your own puzzle")
    ap.add_argument("--answer", help="your own puzzle's answer (with --category)")
    ap.add_argument("--category", default="PHRASE", help="your own puzzle's category (default PHRASE)")
    ap.add_argument("--hint", default="", help="your own puzzle's hint, if it has one")
    ap.add_argument("--called", default="", metavar="LETTERS",
                    help="letters already called before the solver starts, e.g. RSTLNE")
    ap.add_argument("--batch", type=int, metavar="N",
                    help="play N bundled puzzles in a row: a row per puzzle, then averages "
                         "(the table --compare prints, for one solver version)")
    ap.add_argument("--seed", type=int, default=0, help="which random puzzle / batch you get")
    ap.add_argument("--no-judge", action="store_true", help="play without the answer judge")
    ap.add_argument("--no-fill", action="store_true", help="skip the fill-one-word pass (faster)")
    ap.add_argument("--compare", action="store_true",
                    help="play the puzzle(s) 4 times -- no fill or judge, fill only, judge only, "
                         "fill and judge -- and print a table of turns, mistakes and seconds/turn "
                         "for each")
    ap.add_argument("--timing", action="store_true",
                    help="also show where the turns spent their time: share and seconds/turn per "
                         "step (for a --batch, or per configuration with --compare)")
    ap.add_argument("--quiet", action="store_true", help="one line for the whole game instead of one per turn")
    ap.add_argument("--verbose", action="store_true",
                    help="every answer and letter probability behind each turn, timed")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="override a config.py setting for this run, e.g. --set DTYPE=float16 "
                         "--set BEAM_MARGIN=4 (repeat for several; the value is a Python literal, or a bare word "
                         "for a string); `python config.py` lists them")
    ap.add_argument("--no-score-truth", dest="score_truth", action="store_false",
                    help="don't also score the true answer each turn (it never changes a call)")
    args = ap.parse_args(argv)
    if args.compare and (args.no_judge or args.no_fill):
        ap.error("--compare already runs every combination of fill and judge; drop --no-judge/--no-fill")
    for item in args.set:
        try:
            config.override(item)
        except ValueError as e:
            ap.error(str(e))
    if args.verbose or args.timing:
        config.TIMING = True
    config.start_timing()  # before anything else, so loading the model and the puzzles are timed too

    puzzles = config.puzzles()
    if args.list:
        list_puzzles(puzzles, args.answers)
        return
    if args.no_judge:
        config.USE_JUDGE = False
    if args.no_fill:
        config.FILL_SLOTS = False
    check_install()

    if args.new:
        chosen = [ask_for_puzzle()]
    elif args.answer:
        from wof.puzzles import from_text
        chosen = [from_text(args.answer, args.category, args.hint)]
    elif args.batch:
        import random
        order = list(puzzles.play)
        random.Random(args.seed).shuffle(order)
        chosen = order[:args.batch]
    else:
        chosen = [puzzles.get(args.puzzle if args.puzzle is not None else "random", seed=args.seed)]

    if args.compare:
        compare_runs(chosen, puzzles, args)  # loads its own model
        return
    if len(chosen) > 1:
        batch_run(chosen, puzzles, args)  # the same table --compare prints, for one solver version
        return
    solver = config.load_model(verbose=args.verbose)  # spins while it loads, says what and where
    judge = config.make_judge()
    vocab = None
    if config.FILL_SLOTS:
        from wof import term

        with term.spinner("reading the word list for the fill-one-word pass"):
            vocab = config.fill_vocab(puzzles.examples)
    for puzzle in chosen:
        play_one(puzzle, solver, puzzles, args, judge, vocab)
    if config.TIMING and args.quiet:  # one report over the turns of the game played
        from wof import show

        show.print_timing(label=chosen[0].answer, depth=config.TIMING_DEPTH,
                          min_seconds=config.TIMING_MIN_SECONDS)

if __name__ == "__main__":
    main()
