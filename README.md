# Nyx Nonogram Solver

![Competition](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/seriwinda24-del/nonogram-solver-01-run-20261202/rank.svg)
![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/seriwinda24-del/nonogram-solver-01-run-20261202/reward.svg)

Entry for **nonogram-solver-01-run-20261202** ("Build the best nonogram solver, 2 December 2026"): one program, `main.ts` (Node 22, no dependencies), answers 10 nonogram puzzles in a single run within 60 seconds, deterministically.

## Method

- **Exact line solving by counting DP.** Each row/column is solved by a forward/backward dynamic program that counts placements exactly. The counts give both the consensus cells (a cell is forced when one side's count is zero) and per-cell marginals (probability of being filled over all placements of that line).
- **Propagation to a fixed point**, with dirty-line tracking so a trial only re-solves the lines it touches.
- **Single-cell probing** (both values tried; a contradicting value is ruled out, cells both trials agree on are set) for puzzles small enough for it to pay off.
- **Depth-first search** with marginal-guided branching: within the most constrained line, branch on the cell whose marginal is most extreme, trying its likelier value first. Budgets are counted in work (line solves / search nodes), never wall-clock time, so two runs write byte-identical output.
- **Best-effort fallback**: any puzzle not solved within its budget is answered with a marginal-guided grid, so every instance is always answered in the required format.

## Practice-set result (grade-local, process driver)

| instance | points |
|---|---:|
| i001–i006 | 1,000 each |
| i007–i010 | 0 each |

**Score 600,000 / 1,000,000** (house baseline line-guess 1.0.0 scores 200,000 on the same set). Both executions take ~5.3 s of the 60 s budget and reproduce byte for byte.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT — see `LICENSE`.
