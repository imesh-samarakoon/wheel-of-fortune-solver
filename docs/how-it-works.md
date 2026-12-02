# How the solver works

A language model predicts **tokens** — `" Burt"`, `"aster"`, `" THE"` — never single letters. So
"what letter is in slot 7?" is not a question it can answer. Its next-token distribution tells you
about the *next* token, left to right, and nothing about slot 7 given the rest of the board.

The whole design follows from working around that.

## 1. Letter probabilities come from whole answers

Never ask about letters. Make the model write **whole answers that fit the board**, keep the
model's own probability for each, and marginalize:

```
board + category
   │
   ├─► search the model under the board's constraint ──► candidate answers, each with log P
   │
   └─► AnswerPosterior:  P(letter at slot i)   = Σ P(answer) · [answer[i] = letter]
                         P(letter anywhere)    = Σ P(answer) · [letter is in a blank]
                         E[occurrences], entropy, information gain, the posterior after a call
```

Everything a player cares about is a sum over the candidate set, computed exactly
(`wof/posterior.py`). It also makes "what does calling K teach us?" trivial: keep the candidates
consistent with the reveal and renormalize.

This is why the solver needs an **open-weight** model, not a chat API. It needs two things no
hosted chat endpoint offers: constrained decoding (only tokens whose characters fit the board) and
scoring an arbitrary string (`log P(answer | prompt)` for an answer you hand it).

## 2. The board is used twice, in two different ways

- It **decides which answers exist.** At each step we precompute which of the model's ~150,000
  tokens could be written at that board position: a blank takes any *uncalled* letter (either case),
  a revealed letter takes itself, punctuation must match, and nothing may run past the end. Only
  letters are ever hidden, so a digit or a punctuation mark is shown from the start and the search
  has to write it back exactly — `50% OFF SALE` starts life as `50% ___ ____`.
- It is **not** used to score the answers. Each answer's score is the model's plain
  `log P(answer | prompt)` — the product of its tokens' probabilities, plus `log P(stop)` once the
  board is full. Renormalizing that over the board-fitting answers is Bayes' rule,
  `P(answer | clue, board)`. No re-ranking, no hand-tuned features.

Run `explore.py` step 2 and watch the fit share: on an empty board, typically **2-5% of the model's
probability** sits on tokens that could legally be written. The other 95%+ is discarded.

## 3. The search compares answers at the same board position

Plain beam search ranks every live beam together after each token. That is wrong here, because a
partial answer's log P only ever falls as it grows: `" Keeping"` (8 characters, its cost paid)
loses to `" Me"` (3 characters, most of its cost still ahead). On a real puzzle it was cut on the
very first step, by 0.4 nats, and the surviving fragments grew into junk — `"Meehahs Hae Hahs"` at
log P −53, while the true `"KEEPING THE MAIN THING THE MAIN THING"` scored −36.5 and was never
found at all.

So the search is **position-synchronous**: only partial answers that have written the same number of
board characters are ever compared, `BEAMS` are kept at each position, and answers that are further
ahead wait for the others to catch up. Rows at different positions share one batched KV cache (a
waiting row is fed a masked padding token and each row gets its own position ids).

The other half of the same fix: **hold the answer to one letter case.** Once letters are revealed,
the prompt's `Board:` line is nearly the answer in capitals, and copying it is so cheap for the
model that all-caps strings with arbitrary letters in the blanks fill the beams
(`"ZEEPING THE ZAIN THING"`). Writing answers only in the examples' title case makes copying
impossible. (`config.CASE`; set it to `None` to watch this happen.)

Measured on full games (0.5B, CPU):

| puzzle | search | letters called (misses) | truth first a candidate |
|---|---|---|---|
| KEEPING THE MAIN THING… | ranked by token, either case, 32 beams | 24 (14) | turn 24 |
| KEEPING THE MAIN THING… | by position, title case, 16 beams | 18 (8) | turn 9 |
| A STITCH IN TIME SAVES NINE | ranked by token | 13 (3) | turn 8 |
| A STITCH IN TIME SAVES NINE | by position | 10 (0) | turn 4 |

Position search with 12 beams beat token search with **192** beams, in half the time. The
comparison rule was the problem, not the beam count.

## 4. Coverage is the main failure mode

The posterior is only over the answers the search found. If the true answer isn't among them, every
number is confidently wrong — and the search finds a few dozen answers out of an astronomical space.
`explore.py` step 8 measures it by sampling: on an empty board, 64 beams held roughly **5%** of the
model's board-fitting probability. Renormalizing over them treats the other 95% as impossible, so
whatever the top few answers agree on goes to ~100%.

Three things help, and the project uses the last two:

- **Sampling** (`wof/adjust.py`) estimates what the search missed, but needs a lot of draws to be
  anything but noisy, and most sampled answers are junk that merely fits the board. It is a
  diagnostic here, not part of a game (`config.GAME_SAMPLES = 0`).
- **The answer judge** (§5) puts an explicit "the answer is none of these" share in the posterior.
- **Filling one word** (§6) looks for the answer the left-to-right search structurally cannot reach.

## 5. The answer judge: is this real English, or board-fitting junk?

A small base model can end up confident in nonsense simply because nothing better was found —
`"What You Give Me Treats!"` at 63%. The judge (`wof/judge.py`) asks a second model one yes/no
question per candidate ("is this a real, familiar piece of English that fits the category?") and
treats the answer as a likelihood:

```
w(candidate i)    = (1 − u) · p_i · q_i ^ weight
w(none of these)  = u · real_rate ^ weight
```

where `p_i` is the search's probability, `q_i` the judge's score, `u` the prior chance the answer is
none of the candidates, and `real_rate` how highly the judge rates a genuinely real answer. The
point is the last line: if **every** candidate is nonsense, their weights all collapse and the
probability moves to "none of these" rather than to the least-bad nonsense. Paired with
`config.SOLVE_MIN_TOP`, the solver then keeps calling letters instead of confidently guessing junk.
Nothing is ever deleted, so a judge mistake on a pun or an obscure name costs probability, not the
answer.

Two details that were learned the hard way:

- **`real_rate` has to be measured, not guessed.** The first guess, 0.9, was far too high: the judge
  rated the true `"Keeping The Main Thing The Main Thing"` 54% real, so every candidate looked weak
  next to "none of these" and that share ran to 36-53% on early turns. Measured over 200 real
  answers it is ~0.73 (`wof.judge.REAL_RATES`, re-measurable with `calibrate_real_rate`).
- **What "none of these" looks like letter by letter matters.** It defaults to looking like the
  candidates the search found, so the judge can only change a call by reweighting candidates. An
  earlier version used English letter frequencies instead, which ignore the board (a blank in
  `THIN_` is treated like any other) and flipped a real game's turn-2 call to a worse letter.

Wordplay categories need their own question. Asked the generic one, real Before & After answers
rated ~22% and Same Name ~17%, because they genuinely aren't phrases anyone says. Each gets a
question explaining the wordplay (`judge.CATEGORY_RULES`), and Same Name answers are split in code
first — `"STRAWBERRY & PAPER JAM"` becomes `"Strawberry Jam"` + `"Paper Jam"`, each asked about
separately, because the judge rated `"Strawberry & Paper Fan"` as real as the truth.

The judge can also be limited to some categories: `JUDGE_CATEGORIES = ["BEFORE & AFTER"]` asks it about
Before & After puzzles only and plays every other puzzle as if it were off (no questions asked, none
paid for). The default, `None`, asks about every category.

The judge is **optional**. Everything works without it; the solver is simply more willing to believe
a confident-looking piece of nonsense.

## 6. Filling one word: the answer the search cannot reach

`"A WISH COME TRUE"` is the case this exists for. With `COME TRUE` settled, the search still writes
`"A Fish Come True"`, because `" A W"` is an unlikely *start* and the search works left to right —
even though the model rates the whole phrase ~80x higher. Recombining words from other candidates
can't help either, since no partial answer ever wrote "Wish".

So: when every *other* word of the phrase is settled (its most likely word holds
`min_confidence` of the candidates), take the one open board word, put every word from a word list
that fits its pattern into it, and **score each whole answer**. The late payoff then counts, and the
candidate comes from the word list rather than from the model's left-to-right ranking.

The word list is the bundled `data/words.txt` (43,653 common English words, from SCOWL — see the
notice in the file) plus every word that appears in the example answers, which rank above it: a word
that really does turn up in puzzle answers is better evidence than one that is merely English. That
second half alone is a few hundred words and is far too thin — "WISH" is not in it, which is exactly
the word this pass exists to find.

Each fill is a whole answer through the model, so this is the most expensive part of a turn, and
`FILL_MAX_WORDS` bounds it as a **gate rather than a cap**. A board word whose pattern still admits
more than that many words is skipped for now; one that admits fewer has every one of them tried.
The reasoning: this pass is for finding the single word that completes an almost-settled phrase, and
a slot where a thousand words still fit is not that. The next revealed letter usually cuts the count
by an order of magnitude. Truncating to the first *N* words instead would spend the most time on
exactly the slots where the list's ordering is least meaningful, since the list has no frequency
data. Measured on the canonical case (`A ____ _O_E _R_E`, 243 list words fit): the pass scores 447
answers, finds `A WISH COME TRUE`, and the model rates it **10.3x** the best answer the search
itself wrote.

The words the search wrote into that slot itself are kept separately, also bounded, and ranked by
the best log P of a partial answer that wrote each one — a real ordering, so truncating those is
worth doing. A wide search can write over a thousand words into a single slot, and scoring all of
them was once a 20-minute turn.

## 7. Which letter to call

Given a posterior, `wof/policy.py` answers different questions:

| policy | maximizes | when it's right |
|---|---|---|
| `likely` | P(letter is in the puzzle) | on the show: a miss hands the wheel to an opponent |
| `money` | E[occurrences] | the wheel pays per occurrence |
| `info` | expected bits learned | generic uncertainty reduction |
| `decisive` | P(the top answer is right after the call) | reaching the answer in the fewest turns |
| `likely_then_decisive` | `likely`, then `decisive` | the default |

`decisive` exists because of a specific trap. With `"STRAWBERRY & PAPER FAN"` and `"... PAPER JAM"`
in front, `likely` called B, Y, W and S — all certain to be there, all in the same places in every
candidate, and all teaching nothing about which answer it was. `decisive` calls the letter that
separates them. But early on, when the answer may not be among the candidates at all, revealing
sure letters is still worth it, because it gives the model more board to search with. Hence the
switch: `likely` until a few answers hold most of the probability **and** a quarter of the board is
showing. Both conditions matter — on a near-empty board a confident-looking top 4 means nothing
(the beams hold ~5% of the mass), and switching early cost a real game several turns.

## 8. Solving instead of calling

Each turn the solver either calls a letter or guesses the answer. It guesses once its **solve
signal** — the Brier score it expects for its own letter probabilities, mean `p(1−p)`, which needs
no answer key — drops to `SOLVE_AT`, and only if the top answer itself is at least `SOLVE_MIN_TOP`
likely. A wrong guess is ruled out of every later posterior and costs the turn; the board hasn't
changed, so the next turn reuses the same posterior minus that answer rather than re-running the
model.

## 9. Where the seconds go

A contestant on the show calls a letter in about **3-5 seconds**. The solver takes a lot longer, and
"it's the model" is a guess until something measures it, so every step of every turn is timed
(`wof/timing.py`). One **lap** per turn, and inside it a tree of **spans**: each step knows its own
total, how many times it ran, how much of that was *not* in the steps below it (`self`), and the work
it did (forward passes, batch rows, answers scored, words tried). Every forward pass in the codebase
goes through one method, so the model's own time is separable from the Python around it everywhere it
happens. `show.print_timing` is the report; `turn.info["timing"]` is one turn's own tree.

One caveat if you run on a GPU (CUDA, or a Mac's `mps`): those run asynchronously, so a stopwatch
around a model call only sees the call being *queued*, and the seconds land on the next step that
reads a number back (the beam search's candidate loop, the fill pass's score reading). With timing on
the solver now waits for the device at the end of every model call and cache copy (`LLMSolver._sync`),
so each step owns its own time. Timing-off runs don't wait, so a timed run is slightly slower than an
untimed one: read the report for where the seconds go, not for the total. Reports taken before this
on a GPU put the model's time under the wrong names.

Below is the baseline it produced, with the defaults (`Qwen/Qwen2.5-1.5B`, float32, 16 beams,
`EXPAND = 64`, fill on, no judge key, the true answer also scored each turn) on an ordinary 4-core
cloud CPU with no GPU — a short puzzle and a long phrase:

| | `BREAK THE ICE` | `A WISH COME TRUE` |
|---|---|---|
| the whole game | **54.0 s**, 2 turns | **221.3 s**, 7 turns |
| one turn | 27.0 s | 31.6 s (14.4 to 50.1) |
| the model's forward passes | 52.4 s — **97%**, 46 passes | 213.6 s — **97%**, 205 passes, ~1.0 s each |
| everything else (all the Python) | 1.6 s — 3% | 7.7 s — 3% |
| — fill one word | 29.3 s — 54% | 93.0 s — 42% (1,431 answers scored) |
| — beam search | 21.0 s — 39% | 86.1 s — 39% (119 position steps) |
| — carry last turn's answers | — (nothing to carry) | 29.0 s — 13% (15 answers) |
| — score the true answer | 3.6 s — 7% | 13.1 s — 6% (measurement only) |

Five things the numbers say, not all of them obvious beforehand:

- **It is all model passes.** The pure-Python half of the solver — per-slot and per-letter
  probabilities, the policy's one-step lookahead, the beam bookkeeping (72,657 candidate beams
  ranked), 43,653 words matched against a board word — costs 3% of the clock. Optimizing any of it
  is wasted effort. The only levers are how many forward passes there are, how wide each one is, and
  what it is spent on.
- **The prompt is paid for again and again.** `beam_search`, `score_many` and every single `score`
  all begin by running the whole ~250-token prompt to build a KV cache, and throw that cache away
  when they return. In the 7-turn game that is 34 of the 205 passes and roughly **64 s, 29% of the
  game**, re-encoding text that only changes by one board line per turn.
- **Carrying answers forward is one pass each.** `CARRY = 10` re-scores last turn's best answers
  with `score`, one answer per pass: 15 answers, 1.9 s each, 13% of that game — while `score_many`,
  which the fill pass uses, does 300 answers in 13 passes by batching them after one prompt.
- **The fill pass is the most expensive thing in a turn, and it earns it.** 42% of the clock, and it
  is what finds `A WISH COME TRUE` at all (section 6). `FILL_MAX_WORDS` is the dial with the most
  seconds behind it, but turning it down is a search-quality decision, not a free win.
- **Beam search is latency-bound, not throughput-bound.** 119 sequential passes of ~42 rows, 0.58 s
  each; the board's length sets the number of steps and nothing batches across them. A *wider*
  search costs far less than a *longer* board.

Those are the numbers *before* anything was changed, which is what makes them worth writing down:
every optimization from here is checked against them.

### The first two changes: stop re-running the prompt

Both came straight off that list, and neither changes what the solver looks at.

**The prompt's KV cache is kept.** `beam_search`, `score_many` and every `score` used to begin by
running the whole prompt and throw the cache away on return. Now a turn puts the prompt through the
model once (`LLMSolver.warm_prompt`, called by `LLMTurnSolver`) and every call in that turn copies
that cache. `prompt_parts` splits the prompt into the part that is the same all game (the header and
the worked examples) and this board's own block, so each later turn only runs its own block on top of
the shared part's cache — unless `example_reveal="same"` rewrites the examples every turn, in which
case there is nothing to share and the shared pass is skipped. Measured on the 1.5B model here:

| | |
|---|---|
| run the whole ~250-token prompt | 1837 ms |
| copy a cache it already has | **2.6 ms** |
| extend the shared part with one turn's own block | **505 ms** |

**Carried answers go through in one batch.** `CARRY = 10` re-scored last turn's answers with
`score`, one full prompt pass each; it now hands them all to `score_many`, which is one pass of one
row per answer after the prompt. `score` itself is now `score_many` for a single answer.

What that did to the 7-turn game, same puzzle, same settings, same machine:

| | before | after |
|---|---|---|
| the whole game | 221.3 s | **156.4 s** (-29%) |
| one turn | 31.6 s | **22.3 s** |
| forward passes | 205 | 190, and far smaller |
| carry last turn's answers | 29.0 s | **1.6 s** |
| score the true answer | 13.1 s | **2.2 s** |
| the prompt itself | 22.7 s, inside the calls | **5.2 s** (one 2.2 s pass, then ~0.44 s a turn) |
| fill one word | 93.0 s | 78.9 s |
| beam search | 86.1 s | 68.5 s |

The fill and search lines are mostly their own prompt pass moving out of them; like for like they ran
about 5% faster in the second run, which is this machine's run-to-run spread, not the change.
`BREAK THE ICE`, two turns and nothing to carry, went 54.0 s to 48.4 s.

**It is the same solver.** Both games replayed character for character — every candidate,
probability, letter and call — with only the printed seconds different. A 16-beam search scored with
a kept cache against a rebuilt one finds the same 64 answers in the same order, the largest
difference in any answer's log P being 2.6e-05: the same tokens through differently shaped matmuls.
`config.PROMPT_CACHE = 0` restores the old path exactly, for anyone reproducing numbers measured
before it.

### The next round: cut the model's own time

With the clock honest on a GPU (above), a 25-puzzle run on an Apple-silicon laptop put 68-85% of every
turn inside `forward`: 3.4 s of beam search and 1.0 s of fill. Nothing outside the model was left to
shave, so everything below is about how much the model is asked to do, and each one is a `config.py`
setting that can be flipped back (`play.py --set NAME=VALUE` for one run). **On by default:** the frontier-only
search, `DTYPE = "float16"`, `DRAFT_MODEL = "Qwen/Qwen2.5-0.5B"` and `SKIP_SEARCH_ABOVE = 0.9`. To get the
solver as it was before any of them, `--set DTYPE=None --set DRAFT_MODEL=None --set SKIP_SEARCH_ABOVE=None
--set LAZY_BEAMS=False`.

**Frontier-only beam search (`LAZY_BEAMS`, on).** The first search put a partial answer through the model
the moment it was created, in one batch with everything alive: the ~16 being extended, ~16 per position
ahead of them that were only waiting (fed a masked padding token), and answers a better arrival at their
position would push out before they were ever extended. Now a candidate is just `(parent, token, score)`
until its position is the one being extended, and only then does it run: one token on its parent's cached
keys and values. A pass is at most `BEAMS` rows, nothing runs that gets pruned first, and there is no
cache reordering and no padding rows. The answers are the same ones in the same order (checked against the
old search on four puzzles; scores differ by ~5e-5, float rounding from the different batch shapes), and on a
CPU with the 0.5B model it was 1.5-1.9x faster. One subtlety found by a test: an answer that fills the
board used to be finished the moment it appeared, so the `BEAMS` cap at the last position started over
every step and one search could finish more answers than it has beams, which is why `KEEP = 64` is worth
having next to `BEAMS = 16`. The new search finishes them the next pass to keep that.

**Half precision (`DTYPE`, `"float16"`).** Half the bytes per weight and per cached key, and a faster multiply
on a GPU. Measured on the 0.5B and 1.5B models over two puzzles (CPU): the same top answer, the same top ten,
no `nan`, and an answer's log P off by up to 0.04-0.07 nats. `"bfloat16"` was off by up to 0.6 (0.5B) and 9-18
(1.5B) and lost answers from the beam, so it is not the default. On a plain CPU half precision is no faster, so this setting is for a GPU.

**A draft model (`DRAFT_MODEL`).** The search is ~20 passes one after the other; scoring is one batched pass.
So let a smaller model of the same family (`Qwen/Qwen2.5-0.5B` for the 1.5B) do the search, wider and
cheaper, and have the main model score the draft's finalists whole. Every probability in the posterior is
still the main model's own; what changes is which answers it gets to score.

**Skipping the search (`SKIP_SEARCH_ABOVE`).** When last turn's top answer still fits the board and held at
least this much probability, re-score last turn's best answers and fill, and don't search. Nothing new can
be found on such a turn, which is the risk.

**Things that were tried and did not pay.**

- *`BEAM_WINDOW`* (extend several positions per pass, to need fewer passes). It needs no fewer: a
  one-character token always lands on the next position, so each pass makes work for the one after it, and
  the number of passes is the longest chain of tokens among the kept answers, not the board length over the
  window. Measured on `A WISH COME TRUE` and `BURT LANCASTER` (0.5B, CPU): windows of 3, 8 and 100 took
  17/17/17 and 14/14/14 passes against 17 and 15, with up to 12x the rows per pass, and were 1.5-3x slower.
- *`BEAM_MARGIN`* (drop candidates far behind the best at their position). With `BEAMS` already capping a
  pass at 16 rows it saves almost nothing, and it loses answers: a margin of 4 nats kept 23 of the 59
  answers the plain search found on the first puzzle.
- *A custom shared-prompt attention.* The search used to copy every row's view of the prompt's keys and
  values each step. Frontier-only search cuts the rows 4-6x, which cuts that copy by the same factor, and the
  rest would mean replacing `transformers`' attention function for a single-digit-percent gain.

## 10. What this is not

- **Not a measurement of how good the model is at the real show.** The bundled puzzles are
  hand-written in the show's style (see `data/puzzles.json`), and any model trained on the web has
  read the phrases they use. A model recognizing a phrase is not the same as solving a puzzle.
- **Not tuned per puzzle.** Every setting in `config.py` is global. The defaults are the ones that
  worked best across the puzzles they were tried on, which is a small number of puzzles.
- **Small models get things wrong in interesting ways.** With `THE MAIN THING THE MAIN THING`
  showing, the 0.5B model still rates `REEPING`, `SEEPING` and `WEEPING` above `KEEPING`. That is
  the model's own preference, not a bug in the search — and watching it is half the point.
