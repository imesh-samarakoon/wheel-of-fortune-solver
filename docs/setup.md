# Setup

Three things, in order of how much they matter:

1. **Python and the packages** — required.
2. **Hugging Face** (the language model) — required, but there is nothing to sign up for.
3. **TypeSafe** (the optional answer judge) — needs an API key. Skip it and everything works.

At any point, `python config.py` checks all three, prints what it can see and what is missing, and
**offers to fix what it can right there in the terminal** — install the packages, download the
model, take a TypeSafe API key. Nothing below has to be done by hand if you'd rather answer a
question at the prompt.

---

## 1. Python and the packages

Python 3.10 or newer.

```bash
git clone https://github.com/imesh-samarakoon/wheel-of-fortune-solver
cd wheel-of-fortune-solver
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

That pulls in PyTorch, which is the bulk of the download. Then:

```bash
python -m pytest -q     # 165 tests, no model needed, a fraction of a second
python config.py        # what's set, what's missing, and an offer to fill the gaps
```

**Which torch you get.** On Linux, PyPI's `torch` is the **CUDA** build, and it pulls several GB of
`nvidia-*` wheels whether or not you have a GPU. With no GPU, install the CPU-only build first and
the whole environment comes to well under 1 GB:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

On an NVIDIA card you want the default build, or a specific CUDA version from the selector at
<https://pytorch.org/get-started/locally/>. Apple Silicon needs nothing special — the macOS wheel is
CPU-only already, and PyTorch uses the GPU through `mps` automatically.

---

## 2. Hugging Face: the language model

**There is nothing to sign up for.** The default model (`Qwen/Qwen2.5-1.5B`) is openly downloadable,
and `transformers` fetches it the first time you run the solver. You do not need an account, a token,
or the `huggingface-cli`.

What happens on that first run:

- it downloads **~3 GB** for the 1.5B default,
- into `~/.cache/huggingface/` (override with the `HF_HOME` environment variable),
- once. Every later run loads it from there, offline.

**Every run also reads the model from disk into memory**, which is the wait before the first turn. The
model lives in the memory of the Python process, so when `play.py` exits it is gone and the next run reads
it again; nothing keeps it loaded in between. It takes about as much memory as the download (~3 GB for the
1.5B at the default `float16`; twice that at `float32`), plus the same again for the draft model. On a Mac
that is the machine's unified memory, shared by the CPU and GPU, so it counts against the RAM everything
else is using; on an NVIDIA card it goes into the card's own memory. To pay the wait once for many puzzles,
play them in one run (`--batch`).

### Choosing a model

Any **base** causal language model works. Use a base model, not an `-Instruct` or chat one: the
prompt is a plain list of solved puzzles for the model to continue, not a conversation, and an
instruct-tuned model will try to talk to you instead.

| `config.MODEL` | download | notes |
|---|---|---|
| `Qwen/Qwen2.5-0.5B` | ~1 GB | fastest; noticeably worse on long phrases, which makes it fun to watch |
| `Qwen/Qwen2.5-1.5B` | ~3 GB | the default: the smallest one that solves real puzzles |
| `Qwen/Qwen2.5-7B` | ~15 GB | clearly better, needs ~30 GB of RAM in float32 |
| `meta-llama/Llama-3.2-1B` | ~2.5 GB | works, but **gated**: see below |

The solver also loads a second, smaller **draft model** (`config.DRAFT_MODEL`, default
`Qwen/Qwen2.5-0.5B`, ~1 GB) that does the beam search while `MODEL` only scores what it finds. It is fetched
the first time it is needed and costs the memory of both models; set `DRAFT_MODEL = None` to leave it out. It
must use the same tokenizer as `MODEL` (the same family), and it is skipped when it is the same model.

Change `MODEL` in `config.py`. Nothing else needs changing — the vocabulary scan that works out
which tokens can appear inside an answer runs per model at load time.

### How long it takes

Measured on an ordinary cloud CPU, no GPU, default settings:

| | 0.5B | 1.5B |
|---|---|---|
| one search (one turn) | ~4-6 s | ~15 s |
| a turn that also fills a word | +4 s for 253 fills | +31 s for 386 fills |
| a whole short puzzle | `SMALL TALK`: **31 s**, 4 letters | `BREAK THE ICE`: **62 s**, 1 letter |
| the same, `--no-fill` | 21-38 s (three games) | |

A long phrase takes several minutes, because it needs more turns and each turn's search is over a
longer board. A GPU is several times faster.

Those are whole-game numbers, and they were measured before the prompt's KV cache was kept between
a turn's calls, which took a 7-turn game down by about a third (`config.PROMPT_CACHE`). For where a
particular game's seconds actually went — per turn, and per step inside the turn — every run prints
the timing report at the end (`config.TIMING`, see
[`how-it-works.md`](how-it-works.md#9-where-the-seconds-go)); on this hardware ~96% of a turn is the
model's own forward passes, so that is where the remaining wins have to come from.

If a game feels too slow, in order of effect:

```python
MODEL = "Qwen/Qwen2.5-0.5B"   # ~3x faster, and worse in ways that are interesting to watch
FILL_MAX_WORDS = 150          # halves the expensive pass; or FILL_SLOTS = False to skip it
BEAMS = 8                     # halves the search, finds fewer candidates
```

or `play.py --no-fill` for a one-off.

### Gated models (only if you pick one)

A few models — Llama, Gemma — need you to accept a licence on their Hugging Face page first. Then:

```bash
pip install huggingface_hub
huggingface-cli login        # paste a token from huggingface.co/settings/tokens ("read" is enough)
```

The token is stored in `~/.cache/huggingface/token` by Hugging Face itself. **Nothing in this repo
reads or stores it**, and you don't need one at all for the Qwen defaults.

### If the download fails

- **`HTTP Error 429 ... Rate limited. Waiting 43.0s before retry`** on a model you have already
  downloaded. Hugging Face is throttling a *metadata* request, not the weights; `transformers`
  retries on its own and the run continues. To skip the network entirely once the model is cached:

  ```bash
  export HF_HUB_OFFLINE=1
  ```

- **Behind a proxy or firewall**: `transformers` honours `HTTPS_PROXY`.
- **No internet on the machine that runs it**: download on another machine, copy
  `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B` across, and set `HF_HOME` to match.
- **Out of disk**: point `HF_HOME` at a bigger drive, or use the 0.5B model.

---

## 3. TypeSafe: the optional answer judge

### What it does, and why you might want it

The search model only ever judges an answer token by token, so a string like
`"What You Give Me Treats!"` can fit the board, score well enough, and become the top answer simply
because nothing better was found. The **answer judge** asks a second model one yes/no question per
candidate — *"is this a real, familiar piece of English that fits the category?"* — and reweights
the candidates, moving probability to an explicit **"none of these"** share when they are all junk.
The solver then keeps calling letters instead of confidently guessing garbage.

The judge is [TypeSafe](https://typesafe.ai)'s **Jev**, a decision model that answers a typed
question with a probability instead of generating text, which is exactly the shape of this question
and lets one request carry one question per candidate.

`docs/how-it-works.md` §5 has the maths and what went wrong before it was calibrated.

### Running without it

Nothing breaks, and this is how it ships: `USE_JUDGE = False` in `config.py` by default, so
`python config.py` skips it outright (no key, no prompt) and `play.py --compare` only measures
baseline against the fill approach — there's no judge yet to add a third thing to compare.

What you give up: on puzzles where the model can't find the real answer, the solver stays confident
in whatever junk it did find, guesses it, and gets it wrong.

### Turning it on

The short way — make an account at <https://typesafe.ai>, create an API key in its console, set
`USE_JUDGE = True` in `config.py`, then:

```bash
python config.py        # "answer judge off: no TYPESAFE_API_KEY" -> "Enter a TypeSafe API key now?"
```

Say yes and paste it. It is written to `.env` in the repo root (git-ignored, `0600`, nothing else in
it), which `config.py` reads on every later run, so `play.py` and `explore.py` have it too. It then
offers one real question to the API to check the key works. Nothing to export, nothing to edit.

The same thing by hand, if you'd rather:

1. Make an account at <https://typesafe.ai> and create an API key in its console.
2. Put the key in the `TYPESAFE_API_KEY` environment variable:

   ```bash
   export TYPESAFE_API_KEY=...          # macOS / Linux, add it to ~/.zshrc or ~/.bashrc to keep it
   ```
   ```powershell
   $env:TYPESAFE_API_KEY = "..."        # Windows PowerShell, this session only
   setx TYPESAFE_API_KEY "..."          # Windows, permanently
   ```
3. Check it:

   ```bash
   python config.py                      # "answer judge  on"
   ```

**Never put the key in `config.py`**, or in any other tracked file. `.env` is the one place in the
repo it belongs: `.gitignore` covers it, `python config.py` creates it readable only by you, and
`wof/judge.py` itself only ever reads the key from the environment. An `export` in your shell
overrides `.env`, so you can keep using one if you already do.

### What it costs, and the cache

One request per turn, carrying one ~40-token question per candidate — so a game is a few dozen
requests of a few dozen questions. Every answer is cached on disk in `cache/judge_cache.json`
(git-ignored), keyed by model, question version, clue and answer, so replaying a puzzle, or the
candidates carried over between turns, cost nothing. Delete that file to re-ask everything.

### Using a different judge

`wof/judge.py` defines the `AnswerJudge` protocol: one method, `judge(answers, clue) ->
{answer: P(real)}`. Anything that implements it works — `FixedJudge` (hand-set scores, used by the
tests) is the second implementation and shows how little there is to it. If you write one around
another model, re-measure `real_rate` for it with `calibrate_real_rate`: the "none of these" share
is weighed against how highly *your* judge rates a genuinely real answer, and getting it wrong is
the one way to make the judge actively harmful (see how-it-works §5).

### If the judge errors

- `no TypeSafe API key: set the TYPESAFE_API_KEY environment variable` — the variable isn't visible
  to this shell. Run `python config.py` and let it save one to `.env`, re-run `export`, or restart
  the terminal after `setx` on Windows.
- `HTTP 401` — the key is wrong or revoked.
- `HTTP 429` — rate limited. It retries with backoff on its own; if it keeps happening, lower
  `JUDGE_WEIGHT` traffic by playing fewer puzzles at once, or play without the judge.
- Anything else, with the response body quoted — the API said something unexpected. `JUDGE_MODEL` in
  `config.py` is pinned to a specific version on purpose; a model name that no longer exists fails
  here.
