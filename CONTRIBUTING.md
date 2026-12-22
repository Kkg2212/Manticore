# Contributing to Manticore

Anyone can propose a change. Open a pull request from a fork into
[`Kkg2212/Manticore` on `main`](https://github.com/Kkg2212/Manticore).
[@Kkg2212](https://github.com/Kkg2212) reviews contributions before merge.

## Pick a starting point

| Area | A useful first contribution | Where to look |
| --- | --- | --- |
| Search | Add a position where the engine misses a forced mate | [Search tests](tests/test_mcts.py) and [native tests](tests/test_native.py) |
| Time management | Reproduce a time loss with a specific clock and increment | [Clock tests](tests/test_timeman.py) |
| Training | Check how a new feature affects move prediction on held-out games | [Model](src/manticore/model) and [evaluation](src/manticore/eval) |
| Browser play | Reproduce a WebGPU issue or measure CPU fallback speed | [WebAssembly guide](wasm/README.md) |

A [bug report](https://github.com/Kkg2212/Manticore/issues/new) also helps.
Include the engine version, a FEN or move sequence, the UCI commands, and
what happened compared with what you expected. For a large change, consider
opening an issue first to agree on how to measure the improvement.

## Set up a fork

1. [Fork Manticore](https://github.com/Kkg2212/Manticore/fork) on GitHub.
2. Install [uv](https://docs.astral.sh/uv/) on macOS or Linux. A C compiler
   enables native search tests. For optional benchmark tests,
   follow the [Stockfish setup](README.md#benchmarks).
3. Replace `YOUR_USERNAME` with your GitHub username and choose a branch name
   that describes the change.

```sh
git clone https://github.com/YOUR_USERNAME/Manticore.git
cd Manticore
git remote add upstream https://github.com/Kkg2212/Manticore.git
git switch -c improve-clock-budget
uv python install 3.12
uv sync --locked
```

## Test the change

The default tests use small fixtures. You can run them without downloading
games or training a network. For example, start a clock change with
`uv run pytest -q tests/test_timeman.py`. Add a regression test for the
position or behaviour you fixed, then run the full checks.

```sh
uv run ruff check src tests
uv run pytest -q -rs
```

For documentation changes, check the edited links and examples. In the pull
request, say which checks you ran and mention any relevant skips.

## Measure an engine improvement

- **Correctness** — Include a position that fails on the baseline and passes
  with the fix. Show the expected move or outcome.
- **Speed** — Run both versions on the same hardware with the same model,
  positions, backend and search budget. Report timings across repeated runs.
- **Playing strength** — Play each opening twice with colours reversed.
  Report the baseline commit, checkpoints, time control, hardware and
  wins, draws and losses. Include uncertainty when reporting an Elo estimate.
  Faster search or higher move prediction accuracy alone cannot establish an Elo gain.

For a quick comparison of **two checkpoints** with the same engine, use
[prepared game data](README.md#training) with enough held-out openings.
Replace the paths below with local checkpoint paths.

```sh
uv run manticore eval match --model path/to/candidate.pt \
  --opponent path/to/baseline.pt --games 20 --movetime 200
```

This plays ten opening pairs at 200 milliseconds per move. Treat it as a
smoke test. To compare **search code**, run separate builds of the baseline
and candidate with the same weights. The command above runs both checkpoints
through the same code.

## Submit a pull request

Keep each pull request focused. Review the staged diff and leave out tokens,
local datasets, checkpoints and unrelated build outputs. Stage any new files
with `git add path/to/file` before reviewing the diff.

```sh
git add -p
git diff --cached
git commit -m "Improve clock allocation at low time"
git push -u origin HEAD
```

On GitHub, choose **Compare & pull request** on the fork. Set the base to **Kkg2212/Manticore** and **main**,
then fill out the template. A draft is welcome while tests are running.

When the pull request is ready for review, GitHub requests a review from
**@Kkg2212**. Push revisions to the same branch. New changes dismiss an
earlier approval, so the owner can review the final version before merging.
