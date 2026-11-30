# mz2 results (meta-train 4 rounds from empty theta; meta-test r0 vs r4)

Run: ~/evo_b_runs/mz2 (train), mz2_test_r0, mz2_test_r4. Inner loop = deploy3 B --simple
(probe 3, compose, 5 groups of ~10 with an edit before groups 2-5 used at once). Executor
Qwen3.5-9B (thinking off), proposer Claude Opus 5.5. Finished 2026-11-30 02:24Z.

## Meta-test: score per group (g1 = start), r0 = empty theta, r4 = theta after 4 rounds

| test task | relation to dev | theta | g1 | g2 | g3 | g4 | g5 | mean (all) | mean g1-g2 | first group at 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| Wordle hard5 | same family | r0 | 0.57 | 0.47* | 0.78* | 0.61* | 0.59* | 0.60 | 0.52 | never |
| | | r4 | 0.82 | 0.91 | 1.00 | 0.76 | 0.79 | **0.86** | **0.87** | 3 |
| Hangman hard | same family | r0 | 0.76 | 0.91 | 1.00 | 0.94 | 0.73 | 0.87 | 0.84 | 3 |
| | | r4 | 0.80 | 0.92 | 0.96 | 0.91 | 0.78 | 0.88 | 0.86 | never |
| SciWorld grow-plant | seen benchmark, new subtask | r0 | 0.58 | 0.78 | 0.90 | 1.00 | 1.00 | 0.85 | 0.68 | 4 |
| | | r4 | 0.58 | 1.00 | 0.89 | 1.00 | 1.00 | 0.90 | 0.79 | 2 |
| ALFWorld pick&place | unseen | r0 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.81 | 0.50 | 2 |
| | | r4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1 |
| Minesweeper | unseen | r0 | 0.89 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.95 | 2 |
| | | r4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1 |
| Mastermind | unseen | r0/r4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1 |
| 20Q (3 topics pooled) | unseen, not code-solvable | r0 | 0.22 | 0.30 | 0.22 | 0.20 | 0.22 | 0.23 | 0.26 | never |
| | | r4 | 0.11 | 0.30 | 0.22 | 0.20 | 0.11 | 0.19 | 0.21 | never |

\* r0 Wordle hard5 g2-g5: v1-v4 were all rejected by the answer-hardcoding check (they wrote the
seen answers into the word list). The old rule scored such a group 0. These cells were replayed
with the fallback version v0 on the same problems, as the current rule does
(mb/evolve/replay_fallback.py, commit 1e94033; scores in mz2_test_r0/fallback_T5.json). Original
records are untouched.

About 10 problems per group, so one problem is about 0.1. Opus cost: r0 test $28.7, r4 test $22.3.

## Meta-train: start score (g1) per dev task and round

| dev task | r1 (empty) | r2 | r3 | r4 |
|---|---|---|---|---|
| DC | 0.22 | 0.78 | 0.78 | 0.89 |
| Hangman basic | 0.22 | 1.00 | 1.00 | 0.25 (a) |
| BabyAI Open | 0.78 | 1.00 | 1.00 | 1.00 |
| Wordle basic7 | 1.00 | 1.00 | 1.00 | 1.00 (b) |
| BabyAI GoTo, Wordle basic5, SciWorld conductivity | 1.00 | 1.00 | 1.00 | 1.00 |
| mean | 0.75 | 0.97 | 0.97 | 0.88 |

(a) The compose session was blocked by the API content filter (it was writing out the solver's
large embedded word list) and the task started from the plain agent. A rerun from the same theta
was blocked the same way and scored 0.29 on the same problems (mb/evolve/redo_start.py, commit
ef7f640), so 0.25 is kept as the real outcome.
(b) Originally 0.09: a container-name clash (fixed in commit 6962610) made the compose session
fail. The rerun from the same theta on the same problems scored 1.00 (mz2_r4start/g1_scores.json).

Caveat: in meta-train, leave-one-out keeps nodes built partly from the task's own code, so dev
start scores from round 2 on are inflated. The meta-test is not affected.

## Reading

- Same family: clear gain on Wordle hard5 (0.60 -> 0.86 over all groups; every group higher).
  r0 never got an accepted edit (each edit tried to memorise answers); r4 starts from the shared
  letter solver with a large word list, so edits work. Hangman hard: no difference.
- Unseen families: only a faster start (ALFWorld 0 -> 1.0 at g1, Minesweeper 0.89 -> 1.0); r0
  reaches the same ceiling by g2. Mastermind is at ceiling from the start.
- 20Q: no gain (slightly lower, within noise); r4 calls the model 4-8x more (candidate questions
  plus a code vote, carried over from DC) without better questions.
- Summary: theta speeds adaptation (better start, earlier 1.0) and helps most where the test task
  shares the bottleneck with dev tasks; it does not raise the ceiling, and it does not help when
  the bottleneck is the frozen model's own knowledge.
