"""Play a puzzle and watch the solver work through it, one letter at a time.

    python play.py                          a puzzle at random from the bundled 100
    python play.py 42                       puzzle 42
    python play.py "DOUBLE DUTCH"           the first bundled puzzle whose answer contains this
    python play.py --list                   every bundled puzzle, as a board (no spoilers)
    python play.py --new                    type in your own puzzle
    python play.py --answer "A WISH COME TRUE" --category PHRASE
    python play.py --called RSTLNE          start from a board that already shows R S T L N E
    python play.py --batch 10               play ten puzzles and print one row each
    python play.py --verbose                every answer and letter probability, with timing
    python play.py --no-judge               play without the answer judge
    python play.py --no-fill                skip the fill-one-word pass
    python play.py --compare                play it 4 times -- no fill/judge, fill only, judge
                                             only, fill and judge -- and compare turns, mistakes,
                                             seconds/turn
    python play.py --batch 10 --compare      the same comparison, averaged over ten puzzles
    python play.py --batch 10 --compare --parallel  the same, but the 4 configurations run at
                                             once as separate processes, each with its own model

By default each turn prints one line: the board, the letters called so far, how many mistakes
have been made, and what the solver did about it. `--verbose` shows the full picture instead --
what the solver believes, why, and how long each step took -- and `--quiet` goes the other way,
one line for the whole game. `--compare` is for measuring the effect of the fill-one-word pass and
the answer judge: it plays the same puzzle(s) under each combination and prints one row per
combination, averaged if there's more than one puzzle (pair it with `--batch` for that).
`--parallel` runs those 4 combinations as separate processes instead of one after another --
faster, at the cost of loading the model 4 times over (4x the memory, 4x the load time, paid up
front). Settings (model, search width, which letter policy, whether the answer judge is on) all
live in config.py — `python config.py` prints them and checks your setup.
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
        if judge is not None and hasattr(judge, "stats"):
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


def _row(*cells: tuple[str, int]) -> str:
    """Left-justify every cell to its column's width and join with two spaces, so a header and
    the rows under it always start each column at the same character offset."""
    return "  ".join(f"{text:<{width}}" for text, width in cells)


def _many_widths(chosen) -> tuple[int, int, int]:
    """(puzzle, category, solver version) column widths for the many-puzzle table: wide enough
    for the longest answer/category/configuration name, or the header, whichever is wider."""
    return (max(len("puzzle"), max(len(p.answer) for p in chosen)),
            max(len("category"), max(len(p.clue.category) for p in chosen)),
            max(len("solver version"), max(len(name) for name, _, _ in COMPARE_RUNS)))


def _print_many_header(widths: tuple[int, int, int]) -> None:
    puzzle_w, category_w, name_w = widths
    print(_row(("puzzle", puzzle_w), ("category", category_w), ("solver version", name_w),
               ("turns", 5), ("mistakes", 8), ("sec/turn", 8)))


def _format_many_row(puzzle, name: str, result: dict, widths: tuple[int, int, int]) -> str:
    puzzle_w, category_w, name_w = widths
    return _row((puzzle.answer, puzzle_w), (puzzle.clue.category, category_w), (name, name_w),
               (str(result["turns"]), 5), (str(result["mistakes"]), 8),
               (f"{result['seconds_per_turn']:.1f}", 8))


def _print_summary_table(rows: list[tuple[str, list[dict]]]) -> None:
    """The final table every `--compare` run ends with: one row per ``COMPARE_RUNS`` entry,
    averaged over however many puzzles were played under it."""
    name_width = max(len("solver version"), max(len(name) for name, _ in rows))
    print()
    print(_row(("solver version", name_width), ("turns", 6), ("mistakes", 9), ("sec/turn", 9),
               ("solved", 6)))
    for name, results in rows:
        n = len(results)
        avg_turns = sum(r["turns"] for r in results) / n
        avg_mistakes = sum(r["mistakes"] for r in results) / n
        avg_seconds = sum(r["seconds_per_turn"] for r in results) / n
        solved = sum(r["won"] for r in results)
        print(_row((name, name_width), (f"{avg_turns:.1f}", 6), (f"{avg_mistakes:.1f}", 9),
                   (f"{avg_seconds:.1f}", 9), (f"{solved}/{n}", 6)))
    print()


def _warn_if_no_judge() -> None:
    if config.make_judge(quiet=True) is None:
        print("note: no answer judge available (see `python config.py`), so the 'judge only' and\n"
              "      'fill + judge' rows below have no judge either -- they'll match the baseline.\n")


def compare_runs(chosen, puzzles, args) -> None:
    """--compare: play every puzzle in ``chosen`` once per row of ``COMPARE_RUNS``, then print a
    table averaging turns, mistakes and seconds/turn over each row.

    Serial (the default): one model, judge and fill vocabulary, loaded once and reused across all
    4 configurations -- ``config.FILL_SLOTS`` is flipped between runs since ``config.turn_solver``
    reads it to decide whether to build the fill pass. ``--parallel`` instead runs the 4
    configurations as separate processes, each with its own model (``_compare_parallel``): the
    only way to run them concurrently, since ``LLMSolver``'s caches (prompt KV cache, legal-move
    cache) are plain dicts with no locking, so sharing one model across threads would race.

    One puzzle gets the full turn-by-turn transcript under each configuration's own heading
    (``_compare_single``); several get one table instead, a row per puzzle per configuration
    (``_compare_many``) -- a full transcript for each would be most of a screen per puzzle, which
    doesn't scale.
    """
    _warn_if_no_judge()
    if getattr(args, "parallel", False):
        rows = _compare_parallel(chosen, puzzles, args)
    else:
        from wof import term

        solver = config.load_model(verbose=args.verbose)
        judge = config.make_judge(quiet=True)
        with term.spinner("reading the word list for the fill-one-word pass"):
            vocab = config.fill_vocab(puzzles.examples)
        fill_before = config.FILL_SLOTS
        try:
            if len(chosen) == 1:
                rows = _compare_single(chosen[0], solver, puzzles, args, judge, vocab)
            else:
                rows = _compare_many(chosen, solver, puzzles, args, judge, vocab)
        finally:
            config.FILL_SLOTS = fill_before
    _print_summary_table(rows)


def _compare_single(puzzle, solver, puzzles, args, judge, vocab) -> list[tuple[str, list[dict]]]:
    """One puzzle: the ordinary turn-by-turn transcript under each configuration's own heading."""
    transcript_args = argparse.Namespace(**{**vars(args), "quiet": False, "verbose": False})
    rows = []
    for i, (name, fill_on, judge_on) in enumerate(COMPARE_RUNS):
        if i:
            print()
        print(f"{name}:")
        config.FILL_SLOTS = fill_on
        result = play_one(puzzle, solver, puzzles, transcript_args,
                          judge if judge_on else None, vocab if fill_on else None)
        rows.append((name, [result]))
    return rows


def _compare_many(chosen, solver, puzzles, args, judge, vocab) -> list[tuple[str, list[dict]]]:
    """Several puzzles, serial: one table, a row per puzzle per configuration, puzzle ascending,
    then configuration in ``COMPARE_RUNS`` order -- each row prints as soon as that puzzle finishes
    that configuration, so the table fills in as the games are played rather than all at once at
    the end.
    """
    widths = _many_widths(chosen)
    _print_many_header(widths)
    silent_args = argparse.Namespace(**{**vars(args), "quiet": True, "verbose": False, "silent": True})
    per_config: dict[str, list[dict]] = {name: [] for name, _, _ in COMPARE_RUNS}
    n = len(chosen)
    for k, puzzle in enumerate(chosen, 1):
        for name, fill_on, judge_on in COMPARE_RUNS:
            config.FILL_SLOTS = fill_on
            label = f"{k:>3}/{n}  "
            result = play_one(puzzle, solver, puzzles, silent_args,
                              judge if judge_on else None, vocab if fill_on else None, label)
            per_config[name].append(result)
            print(_format_many_row(puzzle, name, result, widths))
    return [(name, per_config[name]) for name, _, _ in COMPARE_RUNS]


def _compare_worker(name: str, fill_on: bool, judge_on: bool, chosen, puzzles, args,
                    capture_transcript: bool) -> tuple[str, list[dict], str]:
    """``--compare --parallel``: runs in its own process. Loads a private model, judge and fill
    vocabulary (``compare_runs``: none of ``LLMSolver``'s caches are safe to share across
    processes or threads), plays every puzzle in ``chosen`` under this one configuration, and
    returns ``(name, stats per puzzle, captured output)``.

    The output is captured rather than printed directly, so four processes' lines can't
    interleave into garbage -- the caller prints each worker's block once it's back, in
    ``COMPARE_RUNS`` order. Only ``_compare_parallel``'s single-puzzle case passes
    ``capture_transcript=True``; the many-puzzle table is built from the returned stats instead,
    so there's nothing to capture and this plays silently.

    PyTorch defaults to using every CPU core for its own math, so ``len(COMPARE_RUNS)`` processes
    doing that at once oversubscribes the machine by that factor -- capped here to roughly an even
    share of the cores instead, which is the main thing standing between this and a locked-up
    laptop (the other being how much RAM 4 copies of the model need, which this can't fix).
    """
    import contextlib
    import io
    import os

    import torch

    os.environ["WOF_NO_SPINNER"] = "1"  # four spinners fighting over one terminal line is unreadable
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // len(COMPARE_RUNS)))
    config.FILL_SLOTS = fill_on
    solver = config.load_model(verbose=False, quiet=True)
    judge = config.make_judge(quiet=True) if judge_on else None
    vocab = config.fill_vocab(puzzles.examples) if fill_on else None
    run_args = argparse.Namespace(**{**vars(args), "verbose": False,
                                     "quiet": not capture_transcript,
                                     "silent": not capture_transcript})

    results = []
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf) if capture_transcript else contextlib.nullcontext():
        for puzzle in chosen:
            results.append(play_one(puzzle, solver, puzzles, run_args, judge, vocab))
    return name, results, buf.getvalue()


def _compare_parallel(chosen, puzzles, args) -> list[tuple[str, list[dict]]]:
    """``--compare --parallel``: one worker process per row of ``COMPARE_RUNS`` (``_compare_worker``),
    each loading its own model, judge and fill vocabulary. Costs ~4x the model's memory and ~4x
    the load time, paid once, up front, in exchange for the 4 configurations' turns running at the
    same time instead of one after another.
    """
    import multiprocessing as mp

    print(f"note: --parallel loads {len(COMPARE_RUNS)} separate copies of the model, one per "
          f"worker -- about {len(COMPARE_RUNS)}x the memory and load time, up front.\n")
    capture_transcript = len(chosen) == 1
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=len(COMPARE_RUNS)) as pool:
        pending = [pool.apply_async(_compare_worker,
                                    (name, fill_on, judge_on, chosen, puzzles, args, capture_transcript))
                  for name, fill_on, judge_on in COMPARE_RUNS]
        collected = {name: (results, text) for name, results, text in (f.get() for f in pending)}

    if capture_transcript:
        for i, (name, _, _) in enumerate(COMPARE_RUNS):
            if i:
                print()
            print(f"{name}:")
            print(collected[name][1], end="")
        return [(name, collected[name][0]) for name, _, _ in COMPARE_RUNS]

    widths = _many_widths(chosen)
    _print_many_header(widths)
    for i, puzzle in enumerate(chosen):
        for name, _, _ in COMPARE_RUNS:
            print(_format_many_row(puzzle, name, collected[name][0][i], widths))
    return [(name, collected[name][0]) for name, _, _ in COMPARE_RUNS]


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
                    help="play N bundled puzzles in a row and print one line each")
    ap.add_argument("--seed", type=int, default=0, help="which random puzzle / batch you get")
    ap.add_argument("--no-judge", action="store_true", help="play without the answer judge")
    ap.add_argument("--no-fill", action="store_true", help="skip the fill-one-word pass (faster)")
    ap.add_argument("--compare", action="store_true",
                    help="play the puzzle(s) 4 times -- no fill or judge, fill only, judge only, "
                         "fill and judge -- and print a table of turns, mistakes and seconds/turn "
                         "for each")
    ap.add_argument("--parallel", action="store_true",
                    help="with --compare, run the 4 configurations as separate processes, each "
                         "with its own model -- faster, but ~4x the memory and load time")
    ap.add_argument("--quiet", action="store_true", help="one line for the whole game instead of one per turn")
    ap.add_argument("--verbose", action="store_true",
                    help="every answer and letter probability behind each turn, timed")
    ap.add_argument("--no-score-truth", dest="score_truth", action="store_false",
                    help="don't also score the true answer each turn (it never changes a call)")
    args = ap.parse_args(argv)
    if args.compare and (args.no_judge or args.no_fill):
        ap.error("--compare already runs every combination of fill and judge; drop --no-judge/--no-fill")
    if args.parallel and not args.compare:
        ap.error("--parallel only means something with --compare")
    if args.verbose:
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
        compare_runs(chosen, puzzles, args)  # loads its own model(s): one, or one per --parallel worker
        return
    solver = config.load_model(verbose=args.verbose)  # spins while it loads, says what and where
    judge = config.make_judge()
    vocab = None
    if config.FILL_SLOTS:
        from wof import term

        with term.spinner("reading the word list for the fill-one-word pass"):
            vocab = config.fill_vocab(puzzles.examples)
    if args.batch:
        print(f"\nplaying {len(chosen)} puzzles with {config.POLICY}, "
              f"{'judge on' if judge else 'no judge'}:\n")
        if not args.verbose:  # one line per game, unless --verbose asked for the full picture
            args.quiet = True
    for k, puzzle in enumerate(chosen, 1):
        label = f"{k:>3}/{len(chosen)}  " if len(chosen) > 1 else ""
        play_one(puzzle, solver, puzzles, args, judge, vocab, label)
    if config.TIMING and args.quiet:  # one report over every turn of every puzzle played
        from wof import show

        show.print_timing(label=f"{len(chosen)} puzzle{'s' * (len(chosen) != 1)}",
                          depth=config.TIMING_DEPTH, min_seconds=config.TIMING_MIN_SECONDS)


if __name__ == "__main__":
    main()
