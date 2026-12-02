"""config.py is the user-facing surface: check that its settings really reach the solver, and that
`python config.py` reports the setup, offers to fill in what's missing, and prints every setting."""

import os
import pathlib
import re

import pytest

import config
from wof.board import Board
from wof.judge import FixedJudge
from wof.policy import most_likely
from wof.puzzles import from_text
from wof.search import Path, SearchResult, TokenStep


class StubSolver:
    """Stands in for LLMSolver: one fixed search result, and scoring from a table."""

    model_name = "stub"

    def __init__(self, found):
        self.found = list(found)

    def warm_prompt(self, prompt, shared=None):
        pass  # no model, so no prompt cache to fill

    def beam_search(self, prompt, board, **kwargs):
        self.kwargs = kwargs
        paths = [Path(t, [TokenStep(" " + t, s, 0.0)]) for t, s in self.found if board.consistent(t)]
        return SearchResult("beam", prompt, board, paths)

    def score(self, prompt, board, text, case=None):
        return Path(text, [TokenStep(" " + text, -1.0, 0.0)])

    def score_many(self, prompt, board, texts, **kwargs):
        return [self.score(prompt, board, t) for t in texts]


def test_the_search_settings_reach_beam_search(monkeypatch):
    monkeypatch.setattr(config, "BEAMS", 7)
    monkeypatch.setattr(config, "EXPAND", 23)
    monkeypatch.setattr(config, "MAX_PER_FIRST_WORD", 3)
    monkeypatch.setattr(config, "FILL_SLOTS", False)
    puzzle = from_text("SMALL TALK", "PHRASE")
    solver = StubSolver([("Small Talk", -2.0)])
    look = config.turn_solver(solver, puzzle, [])
    look(puzzle.board())
    assert solver.kwargs["beams"] == 7
    assert solver.kwargs["expand"] == 23
    assert solver.kwargs["max_per_first_word"] == 3
    assert solver.kwargs["case"] == config.ANSWER_STYLE  # answers written in the examples' style


def test_fill_slots_needs_a_vocab_when_it_is_on(monkeypatch):
    monkeypatch.setattr(config, "FILL_SLOTS", True)
    with pytest.raises(ValueError, match="vocab"):
        config.turn_solver(StubSolver([]), from_text("SMALL TALK", "PHRASE"), [])


def test_the_judge_reaches_the_posterior(monkeypatch):
    """A judge that calls every candidate nonsense should move the probability to "none of these"."""
    monkeypatch.setattr(config, "FILL_SLOTS", False)
    monkeypatch.setattr(config, "CARRY", 0)
    puzzle = from_text("SMALL TALK", "PHRASE")
    solver = StubSolver([("Small Talk", -2.0), ("Smarl Tajk", -2.1)])
    plain, _ = config.turn_solver(solver, puzzle, [])(puzzle.board())
    assert plain.unknown_mass == 0.0

    judge = FixedJudge({}, default=0.02)  # "none of these are real English"
    judged, _ = config.turn_solver(solver, puzzle, [], judge=judge)(puzzle.board())
    assert judged.unknown_mass > 0.5
    assert judge.asked  # it really was asked


def test_make_judge_is_off_without_a_key(monkeypatch, capsys):
    from wof import judge as judge_mod

    monkeypatch.delenv(judge_mod.API_KEY_ENV, raising=False)
    monkeypatch.setattr(config, "USE_JUDGE", True)
    assert config.make_judge() is None
    assert judge_mod.API_KEY_ENV in capsys.readouterr().out  # says what to set, once
    monkeypatch.setattr(config, "USE_JUDGE", False)
    assert config.make_judge(quiet=True) is None


def test_play_kwargs_and_the_policy_name(monkeypatch):
    monkeypatch.setattr(config, "POLICY", "likely")
    kw = config.play_kwargs()
    assert kw["policy"] is most_likely
    assert kw["solve_at"] == config.SOLVE_AT and kw["min_top"] == config.SOLVE_MIN_TOP
    monkeypatch.setattr(config, "POLICY", "nonsense")
    with pytest.raises(ValueError, match="POLICY"):
        config.letter_policy()


def test_the_bundled_puzzles_and_their_word_list_load():
    ps = config.puzzles()
    vocab = config.fill_vocab(ps.examples)
    assert len(vocab) > 100
    board = Board.from_answer("A WISH COME TRUE", set("AELOR"))
    assert board.template == "A ____ _O_E _R_E"


# --- `python config.py`: the checks, the questions, and the grouped printout -----------------------

def all_setting_names() -> set[str]:
    """Every ALL-CAPS setting assigned in config.py, as the file itself spells them."""
    source = pathlib.Path(config.__file__).read_text()
    found = set(re.findall(r"^([A-Z][A-Z0-9_]*)[ \t]*=", source, re.MULTILINE))
    return found - {"HERE", "CONFIG_FILE", "ENV_FILE", "REQUIREMENTS", "LABEL", "SETTING_GROUPS",
                    "ENV_LOADED"}  # the file's own plumbing, not settings anyone tunes


def test_every_setting_is_printed_in_exactly_one_group():
    """A setting added above but left out of SETTING_GROUPS would never be printed. Catch it here."""
    grouped = [name for _, _, names in config.SETTING_GROUPS for name in names]
    assert len(grouped) == len(set(grouped)), "a setting is in two groups"
    assert set(grouped) == all_setting_names()
    assert list(config.settings()) == grouped


def test_the_groups_are_functional_and_keep_each_feature_together():
    groups = {title: names for title, _, names in config.SETTING_GROUPS}
    assert "BEAMS" in groups["the word search"] and "KEEP" in groups["the word search"]
    assert all(n.startswith("FILL_") for n in groups["filling one word"])
    assert all(n.startswith("JUDGE_") or n == "USE_JUDGE" for n in groups["the answer judge"])
    assert all(n.startswith("SOLVE_") for n in groups["solving"])
    assert all(n.startswith("TIMING") for n in groups["timing"])


def test_print_settings_prints_a_heading_per_group_then_its_settings(capsys):
    config.print_settings()
    out = capsys.readouterr().out
    for title, what, names in config.SETTING_GROUPS:
        assert f"  {title}  —  {what}" in out
        for name in names:
            assert f"    {name:<22} " in out
    assert out.index("the word search") < out.index("BEAMS") < out.index("the answer judge")


def test_the_setup_block_is_one_marked_line_per_check(capsys):
    gaps = config.check_setup()
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    labels = [line.split()[1] for line in lines]
    assert labels[:2] == ["python", "torch"] and "puzzles" in " ".join(labels)
    assert all(line.startswith(("  ✓", "  ✗", "  ·", "  !")) for line in lines), lines
    assert all(isinstance(gap, config.Gap) for gap in gaps)


def test_a_missing_api_key_is_a_gap_that_offers_to_take_one(monkeypatch):
    from wof import judge as judge_mod

    monkeypatch.delenv(judge_mod.API_KEY_ENV, raising=False)
    monkeypatch.setattr(config, "USE_JUDGE", True)
    gap = next(g for g in config.check_setup() if g.name == "judge_key")
    assert gap.fix is config.enter_api_key and judge_mod.API_KEY_ENV in gap.what

    monkeypatch.setattr(config, "USE_JUDGE", False)  # off on purpose: nothing to fix
    assert not [g for g in config.check_setup() if g.name == "judge_key"]


def test_with_nobody_to_ask_the_gaps_say_what_to_do_by_hand(capsys):
    gap = config.Gap("judge_key", "there's no key", lambda: pytest.fail("it asked"), "export KEY=...")
    config.offer_fixes([gap], ask=False)
    out = capsys.readouterr().out
    assert "there's no key" in out and "by hand:  export KEY=..." in out
    assert "python config.py" in out  # ... and that the CLI can do it for you
    config.offer_fixes([], ask=True)
    assert capsys.readouterr().out == ""  # nothing missing, nothing printed


def test_a_gap_that_is_fixed_does_not_also_print_the_manual_way(capsys):
    config.offer_fixes([config.Gap("judge_key", "there's no key", lambda: True, "export KEY=...")],
                       ask=True)
    assert "by hand" not in capsys.readouterr().out


def test_entering_a_key_saves_it_to_env_and_uses_it_right_away(monkeypatch, tmp_path, capsys):
    """The point of the question: no editor, no export, and the judge is on for the next run."""
    from wof import judge as judge_mod
    from wof import term

    env_file = tmp_path / ".env"
    monkeypatch.setattr(config, "ENV_FILE", env_file)
    monkeypatch.setattr(config, "USE_JUDGE", True)  # off by default; this run has turned it on
    monkeypatch.delenv(judge_mod.API_KEY_ENV, raising=False)
    monkeypatch.setattr(term, "ask_yes_no", lambda q, default=False: "Enter" in q)  # yes, then no
    monkeypatch.setattr(term, "ask_secret", lambda *a, **k: ' "sk-test-abcdef123456" ')

    assert config.enter_api_key() is True
    assert os.environ[judge_mod.API_KEY_ENV] == "sk-test-abcdef123456"
    assert env_file.read_text().endswith(f"{judge_mod.API_KEY_ENV}=sk-test-abcdef123456\n")
    assert oct(env_file.stat().st_mode)[-3:] == "600"  # nobody else's to read
    assert ".env" in capsys.readouterr().out
    assert config.make_judge(quiet=True) is not None  # the judge is on, in this very run


def test_a_key_that_cannot_be_a_key_is_not_saved(monkeypatch, tmp_path, capsys):
    from wof import term

    monkeypatch.setattr(config, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(term, "ask_yes_no", lambda q, default=False: "Enter" in q)
    for pasted, why in [("", "nothing entered"), ("   ", "nothing entered"),
                        ("sk test 123456", "whitespace"), ("sk-123", "too short")]:
        monkeypatch.setattr(term, "ask_secret", lambda *a, **k: pasted)
        assert config.enter_api_key() is False
        assert why in capsys.readouterr().out
    assert not (tmp_path / ".env").exists()


def test_a_pasted_export_line_is_understood_as_the_key():
    assert config._clean_key('TYPESAFE_API_KEY="sk-test-123456"') == "sk-test-123456"
    assert config._clean_key("  'sk-test-123456'  ") == "sk-test-123456"
    assert config._clean_key("sk-test-123456") == "sk-test-123456"


def test_declining_the_key_offers_to_turn_the_judge_off_instead(monkeypatch, tmp_path, capsys):
    from wof import term

    copy = tmp_path / "config.py"
    # simulate someone who already turned the judge on, in their own config.py
    copy.write_text(pathlib.Path(config.__file__).read_text().replace(
        "\nUSE_JUDGE = False\n", "\nUSE_JUDGE = True\n", 1))
    monkeypatch.setattr(config, "CONFIG_FILE", copy)
    monkeypatch.setattr(config, "USE_JUDGE", True)  # restored by monkeypatch, which set_setting edits
    monkeypatch.setattr(term, "ask_yes_no", lambda q, default=False: "Turn the judge off" in q)

    assert config.enter_api_key() is False
    assert "USE_JUDGE = False" in capsys.readouterr().out
    assert "\nUSE_JUDGE = False\n" in copy.read_text()
    assert config.USE_JUDGE is False  # and for the rest of this run


def test_set_setting_rewrites_one_line_and_leaves_the_comments_alone(monkeypatch, tmp_path):
    copy = tmp_path / "config.py"
    copy.write_text(pathlib.Path(config.__file__).read_text())
    monkeypatch.setattr(config, "BEAMS", config.BEAMS)  # set_setting also updates the live value
    monkeypatch.setattr(config, "MODEL", config.MODEL)

    assert config.set_setting("BEAMS", 32, path=copy) is True
    assert config.set_setting("MODEL", "Qwen/Qwen2.5-0.5B", path=copy) is True
    assert "\nBEAMS = 32\n" in copy.read_text()
    assert "\nMODEL = 'Qwen/Qwen2.5-0.5B'\n" in copy.read_text()
    assert "# 16 is the sweet spot on a laptop" in copy.read_text()  # its comment survived
    assert config.BEAMS == 32 and config.set_setting("BEAMS", 32, path=copy) is False

    with pytest.raises(LookupError, match="NOT_A_SETTING"):
        config.set_setting("NOT_A_SETTING", 1, path=copy)
    with pytest.raises(ValueError, match="plain literals"):
        config.set_setting("PUZZLES_FILE", pathlib.Path("/tmp/x.json"), path=copy)


def test_the_env_file_is_a_fallback_and_never_overrides_the_shell(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("# a comment\n\nTYPESAFE_API_KEY=from-the-file\nMALFORMED\n")
    monkeypatch.setenv("TYPESAFE_API_KEY", "from-the-shell")
    assert config.load_env_file(env_file) == []
    assert os.environ["TYPESAFE_API_KEY"] == "from-the-shell"

    monkeypatch.delenv("TYPESAFE_API_KEY")
    assert config.load_env_file(env_file) == ["TYPESAFE_API_KEY"]
    assert os.environ["TYPESAFE_API_KEY"] == "from-the-file"
    assert config.load_env_file(tmp_path / "nothing-here") == []


def test_saving_a_value_twice_replaces_the_line_rather_than_appending(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    config.save_env_value("TYPESAFE_API_KEY", "first", env_file)
    config.save_env_value("OTHER", "x", env_file)
    config.save_env_value("TYPESAFE_API_KEY", "second", env_file)
    lines = [line for line in env_file.read_text().splitlines() if "=" in line]
    assert lines == ["TYPESAFE_API_KEY=second", "OTHER=x"]
    assert env_file.read_text().startswith("# Secrets")  # and it says what the file is


def test_the_model_size_hint_comes_from_the_model_name():
    assert config._size_hint("Qwen/Qwen2.5-0.5B") == "~1 GB"
    assert config._size_hint("Qwen/Qwen2.5-1.5B") == "~3 GB"
    assert config._size_hint("Qwen/Qwen2.5-7B") == "~14 GB"
    assert config._size_hint("some/unlabelled-model") == "~1-15 GB"


def test_nothing_is_installed_or_downloaded_without_a_yes(monkeypatch):
    from wof import term

    monkeypatch.setattr(term, "ask_yes_no", lambda *a, **k: False)
    monkeypatch.setattr("subprocess.call", lambda *a, **k: pytest.fail("it ran pip anyway"))
    assert config.install_packages() is False
    assert config.download_model() is False


def test_status_prints_the_setup_the_gaps_and_the_settings_without_asking_anything(capsys):
    config.status(fix=False)
    out = capsys.readouterr().out
    assert "── SETUP " in out and "── SETTINGS " in out
    assert "[y/N]" not in out and "[Y/n]" not in out
    assert "the word search" in out and "edit config.py to change any of these" in out


def test_a_yes_downloads_the_model_through_the_hub(monkeypatch, tmp_path, capsys):
    """No network here: the hub's downloader is stubbed, so this checks the wiring and the answer."""
    import sys
    import types

    from wof import term

    asked = []
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = lambda model, **kw: asked.append(model) or str(tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(term, "ask_yes_no", lambda *a, **k: True)
    monkeypatch.setattr(config, "_cached_model", lambda *a: tmp_path)

    assert config.download_model() is True
    assert asked == [config.MODEL]
    assert "downloaded" in capsys.readouterr().out


def test_a_download_that_fails_says_so_and_changes_nothing(monkeypatch, capsys):
    import sys
    import types

    from wof import term

    hub = types.ModuleType("huggingface_hub")

    def boom(model, **kw):
        raise OSError("no space left on device")

    hub.snapshot_download = boom
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(term, "ask_yes_no", lambda *a, **k: True)

    assert config.download_model() is False
    assert "no space left on device" in capsys.readouterr().out


def test_load_model_spins_and_leaves_one_line_saying_what_it_loaded(monkeypatch, capsys):
    """The wait the loading icon exists for. A stub model, so no weights are touched."""
    from wof import search

    monkeypatch.setattr(config, "DTYPE", None)  # (the speed settings have their own tests below)
    monkeypatch.setattr(config, "DRAFT_MODEL", None)

    class StubLLM:
        model_name = "stub/model"
        device = "cpu"
        token_text = {i: "x" for i in range(1234)}
        end_ids = [0, 1]

        def __init__(self, model, device=None):
            self.model, self.asked_device = model, device

    monkeypatch.setattr(search, "LLMSolver", StubLLM)
    solver = config.load_model()
    assert (solver.model, solver.asked_device) == (config.MODEL, config.DEVICE)
    assert solver.prompt_cache == config.PROMPT_CACHE
    assert capsys.readouterr().out == ("  ✓ stub/model on cpu  1,234 of its tokens can appear "
                                       "inside an answer, 2 can end one\n")
    config.load_model(quiet=True)
    assert capsys.readouterr().out == ""  # quiet is quiet: not even the result line


def test_load_model_minimal_leaves_no_line_and_passes_quiet_to_the_solver(monkeypatch, capsys):
    """``verbose=False`` (``play.py``'s default): no result line, and the solver loads quietly."""
    from wof import search, term

    monkeypatch.setattr(config, "DTYPE", None)
    monkeypatch.setattr(config, "DRAFT_MODEL", None)

    class StubLLM:
        model_name = "stub/model"
        device = "cpu"

        def __init__(self, model, device=None, quiet=False):
            self.model, self.asked_device, self.quiet = model, device, quiet

    labels = []

    class RecordingSpinner:
        def __init__(self, label="", **kwargs):
            labels.append(label)

        def start(self):
            return self

        def stop(self, final=None):
            return 0.0

    monkeypatch.setattr(search, "LLMSolver", StubLLM)
    monkeypatch.setattr(term, "Spinner", RecordingSpinner)
    monkeypatch.setattr(config, "_downloaded_size_gb", lambda model="": 3.14)
    solver = config.load_model(verbose=False)
    assert (solver.model, solver.asked_device, solver.quiet) == (config.MODEL, config.DEVICE, True)
    assert solver.prompt_cache == config.PROMPT_CACHE
    assert labels == [f"loading {config.MODEL} into memory  (3.1 GB of weights)"]
    assert capsys.readouterr().out == ""  # the line it used to leave is --verbose's job now

    labels.clear()
    config.load_model(quiet=True, verbose=False)
    assert labels == []  # quiet overrides verbose: no spinner either
    assert capsys.readouterr().out == ""


def test_quiet_loading_silences_the_noisy_logger_and_restores_it():
    """``_quiet_loading``: the torch warning macOS leaves on every load, hidden while it matters."""
    import logging

    from wof.search import _quiet_loading

    logger = logging.getLogger("torch.distributed.elastic.multiprocessing.redirects")
    logger.setLevel(logging.WARNING)
    try:
        with _quiet_loading():
            assert logger.level == logging.ERROR
        assert logger.level == logging.WARNING
    finally:
        logger.setLevel(logging.NOTSET)


def test_override_sets_a_setting_from_a_name_value_string(monkeypatch):
    for name in ("BEAM_MARGIN", "DTYPE", "BEAMS", "SKIP_SEARCH_ABOVE"):
        monkeypatch.setattr(config, name, getattr(config, name))  # so the run restores them
    config.override("beam_margin=4.5")
    config.override("DTYPE=float16")  # a bare word is a string
    config.override("BEAMS = 32")
    config.override("SKIP_SEARCH_ABOVE=None")
    assert (config.BEAM_MARGIN, config.DTYPE, config.BEAMS, config.SKIP_SEARCH_ABOVE) == (4.5, "float16", 32, None)


@pytest.mark.parametrize("bad", ["NOT_A_SETTING=1", "BEAMS", "=3"])
def test_override_refuses_what_is_not_a_setting(bad):
    with pytest.raises(ValueError, match="NAME=VALUE"):
        config.override(bad)


def _recording_llm(loaded):
    class StubLLM:
        model_name, device, token_text, end_ids = "stub/model", "cpu", {0: "x"}, [0]

        def __init__(self, model, device=None, quiet=False, dtype=None):
            self.model, self.dtype, self.draft = model, dtype, None
            loaded.append((model, dtype))

    return StubLLM


def test_the_default_speed_settings_are_half_precision_a_draft_model_and_skipping(monkeypatch):
    assert config.DTYPE == "float16"
    assert config.DRAFT_MODEL == "Qwen/Qwen2.5-0.5B"
    assert config.SKIP_SEARCH_ABOVE == 0.9


def test_load_model_gives_the_main_and_the_draft_model_the_same_precision(monkeypatch):
    from wof import search

    loaded = []
    monkeypatch.setattr(search, "LLMSolver", _recording_llm(loaded))
    monkeypatch.setattr(config, "MODEL", "Qwen/Qwen2.5-1.5B")
    monkeypatch.setattr(config, "DRAFT_MODEL", "Qwen/Qwen2.5-0.5B")
    monkeypatch.setattr(config, "DTYPE", "float16")
    solver = config.load_model(quiet=True, verbose=False)
    assert loaded == [("Qwen/Qwen2.5-1.5B", "float16"), ("Qwen/Qwen2.5-0.5B", "float16")]
    assert solver.draft.model == "Qwen/Qwen2.5-0.5B"


def test_there_is_no_draft_when_it_is_off_or_is_the_main_model_itself(monkeypatch):
    from wof import search

    for draft in (None, "", "Qwen/Qwen2.5-1.5B"):
        loaded = []
        monkeypatch.setattr(search, "LLMSolver", _recording_llm(loaded))
        monkeypatch.setattr(config, "MODEL", "Qwen/Qwen2.5-1.5B")
        monkeypatch.setattr(config, "DRAFT_MODEL", draft)
        assert config.load_model(quiet=True, verbose=False).draft is None
        assert len(loaded) == 1


# --- JUDGE_CATEGORIES: the judge only for some kinds of puzzle ------------------------------------------

def test_the_judge_is_asked_about_every_category_by_default(monkeypatch):
    monkeypatch.setattr(config, "JUDGE_CATEGORIES", None)
    assert config.judge_applies("PHRASE") and config.judge_applies("BEFORE & AFTER")


def test_the_shipped_default_leaves_the_judge_on_for_every_category():
    assert config.JUDGE_CATEGORIES is None


@pytest.mark.parametrize("setting", [["BEFORE & AFTER"], ("before & after",), "Before & After", [" before & after "]])
def test_the_judge_can_be_limited_to_before_and_after(monkeypatch, setting):
    monkeypatch.setattr(config, "JUDGE_CATEGORIES", setting)
    assert config.judge_applies("BEFORE & AFTER") and config.judge_applies("Before & After")
    assert not config.judge_applies("PHRASE") and not config.judge_applies("SAME NAME")


def test_a_puzzle_outside_the_chosen_categories_is_played_without_the_judge(monkeypatch):
    monkeypatch.setattr(config, "FILL_SLOTS", False)
    monkeypatch.setattr(config, "JUDGE_CATEGORIES", ["BEFORE & AFTER"])
    judge = FixedJudge({})
    phrase = config.turn_solver(None, from_text("SMALL TALK", "PHRASE"), [], judge=judge)
    wordplay = config.turn_solver(None, from_text("CHARIOTS OF FIRE EXTINGUISHERS", "BEFORE & AFTER"), [], judge=judge)
    assert phrase.judge is None
    assert wordplay.judge is judge
    monkeypatch.setattr(config, "JUDGE_CATEGORIES", None)
    assert config.turn_solver(None, from_text("SMALL TALK", "PHRASE"), [], judge=judge).judge is judge


def test_override_can_set_judge_categories_from_the_command_line(monkeypatch):
    monkeypatch.setattr(config, "JUDGE_CATEGORIES", None)
    config.override('JUDGE_CATEGORIES=["BEFORE & AFTER"]')
    assert config.JUDGE_CATEGORIES == ["BEFORE & AFTER"]
    config.override("JUDGE_CATEGORIES=BEFORE & AFTER")  # a bare word is a string
    assert config.judge_applies("BEFORE & AFTER") and not config.judge_applies("PHRASE")
