"""The options that trade some of what the solver looks at for speed: a draft model that does the
beam search, and skipping the search when last turn's answer is still standing. Fakes stand in
for the models; what is tested is who is asked to do what."""

from wof.board import Board
from wof.calling import LLMTurnSolver
from wof.puzzles import Clue, Puzzle
from wof.search import Path, SearchResult, TokenStep

EXAMPLES = [Puzzle("BURT LANCASTER", Clue("PERSON", year="1983"))]


class FakeSolver:
    """Writes the answers in ``finds`` (log P -1 each), and scores any answer it is handed at ``score``."""

    def __init__(self, name, finds=("Small Talk",), score=-2.0):
        self.name, self.finds, self.score, self.draft = name, list(finds), score, None
        self.warmed, self.searches, self.scored = [], [], []

    def warm_prompt(self, prompt, shared=None):
        self.warmed.append(prompt)

    def beam_search(self, prompt, board, **kw):
        self.searches.append(kw)
        paths = [Path(" " + t, [TokenStep(" " + t, -1.0 - i, 0.0)]) for i, t in enumerate(self.finds)]
        return SearchResult("beam", prompt, board, [p for p in paths if board.consistent(p.answer)],
                            trace=[{"position": 0}], words=[{"Small": -1.0}])

    def score_many(self, prompt, board, texts, **kw):
        self.scored.append(list(texts))
        return [Path(t, [TokenStep(" " + t, self.score - 0.1 * k, 0.0)]) for k, t in enumerate(texts)]

    def score(self, prompt, board, text, case=None):
        return self.score_many(prompt, board, [text])[0]


BOARD = Board.from_answer("SMALL TALK")


def test_a_draft_model_searches_and_the_main_model_scores_what_it_found():
    main = FakeSolver("main", finds=["Wrong Answer"])
    main.draft = FakeSolver("draft", finds=["Small Talk", "Small Walk", "Small Talk"])
    look = LLMTurnSolver(main, Clue("PHRASE"), EXAMPLES, draft_beams=32, draft_keep=7)
    post, info = look(BOARD)
    assert main.searches == []  # the main model never searched
    assert main.draft.searches[0]["beams"] == 32 and main.draft.searches[0]["keep"] == 7
    assert main.scored == [["Small Talk", "Small Walk"]]  # each distinct answer once, whole
    assert set(post.answers) == {"SMALL TALK", "SMALL WALK"}
    assert info["beam"].words == [{"Small": -1.0}]  # the draft's word bank is what the fill pass gets
    assert main.warmed and main.draft.warmed == main.warmed  # both models keep this turn's prompt


def test_without_a_draft_the_main_model_searches_as_before():
    main = FakeSolver("main")
    look = LLMTurnSolver(main, Clue("PHRASE"), EXAMPLES)
    look(BOARD)
    assert len(main.searches) == 1 and "window" not in main.searches[0]


def test_window_and_margin_reach_the_search_only_when_asked_for():
    main = FakeSolver("main")
    LLMTurnSolver(main, Clue("PHRASE"), EXAMPLES, window=3, margin=4.0)(BOARD)
    assert main.searches[0]["window"] == 3 and main.searches[0]["margin"] == 4.0


def test_a_confident_standing_answer_skips_the_next_turns_search():
    main = FakeSolver("main", finds=["Small Talk"])
    look = LLMTurnSolver(main, Clue("PHRASE"), EXAMPLES, skip_search_above=0.9, carry=10)
    look(BOARD)  # nothing to skip yet: it searches, and SMALL TALK is the only candidate (100%)
    assert len(main.searches) == 1
    post, info = look(BOARD.reveal("A", "SMALL TALK"))
    assert len(main.searches) == 1  # no second search
    assert main.scored[-1] == ["Small Talk"] and info["beam"].trace == []  # re-scored under the new board
    assert post.answers == ["SMALL TALK"]


def test_it_searches_again_once_the_answer_is_ruled_out_or_not_sure_enough():
    main = FakeSolver("main", finds=["Small Talk", "Small Walk"])
    look = LLMTurnSolver(main, Clue("PHRASE"), EXAMPLES, skip_search_above=0.9)
    look(BOARD)  # two candidates, the top one far short of 90%: so this turn's answer is not sure enough
    look(BOARD.reveal("A", "SMALL TALK"))
    assert len(main.searches) == 2
    # a miss that rules the top answer out: it can't be carried, so it must search
    main.finds = ["Small Talk"]
    look.reset()
    look(Board("_____ ____", frozenset()))
    look(Board("_____ ____", frozenset("S")))  # S called and absent: "SMALL TALK" no longer fits
    assert len(main.searches) == 4


def test_with_the_setting_off_every_turn_searches():
    main = FakeSolver("main")
    look = LLMTurnSolver(main, Clue("PHRASE"), EXAMPLES)
    look(BOARD)
    look(BOARD.reveal("A", "SMALL TALK"))
    assert len(main.searches) == 2
