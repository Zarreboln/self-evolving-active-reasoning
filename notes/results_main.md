# ReCo: main results on seven unseen tasks (as of 2026-11-30)

**Setting.** The executor is a frozen Qwen3.5-9B (thinking off). Every method that edits or searches harness code uses Claude Opus 5.5 (via Claude Code). Meta-training tasks: Wordle 5 (wordle basic5), Wordle 7 (wordle basic7), Hangman (hangman basic), BabyAI GoTo (GoToLocal), BabyAI Open, SciWorld (ScienceWorld test-conductivity), DC (AR-Bench). Unseen tasks (meta-test): the 7 in Table 1, never seen during meta-training: Mastermind, ALFWorld (pick-and-place), 20 Questions, Minesweeper (new benchmarks), and Wordle hard (wordle hard5), Hangman hard, Grow plant (ScienceWorld grow-plant) (new subtasks of seen benchmarks). Scores are mean success or score in [0, 1] on the test split.

**Meta-test on an unseen task (θ frozen).** The problems are split once into five fixed problem sets, A to E, of about 10 problems each, so one problem is about 0.1. The first 3 problems are a probe. The harness composed from θ (H₀) plays set A; before each later set Opus adapts (edits) the code, and the new version plays that set at once (adapt ×4). A version that the cluster's check rejects (e.g. for hard-coding answers) is replaced by the last accepted version.

**Notation.** θ = what meta-training produces: the component library (each component = code + description; organised by how many tasks share it, with the structure tree), start guidance and edit guidance. r0 = empty θ (no meta-learning); r4 = θ after 4 rounds of meta-training.

## Table 1. All methods on the 7 unseen tasks

| Method | Wordle hard | Hangman hard | Grow plant | ALFWorld | Minesweeper | Mastermind | 20 Questions | Mean over 7 | Opus cost | Edits at meta-test? |
|---|---|---|---|---|---|---|---|---|---|---|
| *relation to meta-training tasks* | *same family* | *same family* | *seen benchmark, new subtask* | *unseen* | *unseen* | *unseen* | *unseen; needs the model's knowledge* | | | |
| Official agent | 0.22 | 0.09 | 0.23 | 0.58 | 0.11 | 0.56 | 0.06 | 0.26 | $0 | no |
| Meta-Harness (per benchmark) | 0.49 | 0.71 | 0.15 | – | – | – | – | 0.45 (3 tasks) | ≥ $114 (3 searches) | no (frozen) |
| Meta-Harness (global) | 0.48 | 0.69 | 0.27 | 0.96 | 0.41 | 0.99 | 0.29 | 0.59 | ≥ $17 | no (frozen) |
| Harness² | 0.31 | 0.32 | 0.23 | 0.58 | 0.72 | 0.82 | 0.08 | 0.44 | $110 | yes (streams the unseen tasks) |
| Meta-Skills | 0.14 | 0.40 | 0.64 | 0.92 | 0.96 | 0.96 | 0.12 | 0.59 | $257 | yes (builds a harness per problem) |
| ReCo: empty θ, no edit (r0, set A) | 0.57 | 0.76 | 0.58 | 0.00 | 0.89 | 1.00 | 0.22 | 0.57 | no meta-training | no |
| ReCo: empty θ, 4 edits (r0, sets A–E) | 0.60 | 0.87 | 0.85 | 0.81 | 0.98 | 1.00 | 0.23 | 0.76 | $29 (meta-test) | yes (4 edits) |
| ReCo: learned θ, no edit (r4, set A) | 0.82 | 0.80 | 0.58 | 1.00 | 1.00 | 1.00 | 0.11 | 0.76 | $108 meta-training | no |
| **ReCo: learned θ, 4 edits (r4, sets A–E)** | **0.86** | **0.88** | **0.90** | **1.00** | **1.00** | **1.00** | 0.19 | **0.83** | $108 meta-training + $22 meta-test | yes (4 edits) |

- Meta-Harness (per benchmark) searches one harness per meta-training benchmark and is tested only on the same benchmark's new subtask. **Meta-Harness (global)** searches one harness on all 7 meta-training tasks and is tested on all 7 unseen tasks. Three of its five search rounds hit the official 40-minute proposer limit without a candidate; the top three by search score went to the selection split, which chose c002 (selection 0.659 vs 0.655 and 0.112). Its cost counts only the two rounds that finished, so it is a lower bound.
- ACE was not run.
- The "no edit" rows use no edits at meta-test. They are the fair comparison with frozen Meta-Harness, and their difference (0.57 → 0.76) is what the learned θ adds to the start.
- Problems scored: ours 47 per task (21 ALFWorld, 30 ScienceWorld; the first 3 problems are a probe played by the plain agent and are not scored); baselines 50 (24 ALFWorld, 33 ScienceWorld).

## Table 2. Effect of meta-learning on the unseen tasks, per problem set

Compare r0 and r4 within a column (same problems). Do not read a row from left to right as a learning curve: the sets differ in difficulty and one problem is about 0.1. For example, r4 played Wordle sets C and D with the same code (the edit before D made no change) and scored 1.00 and 0.76. Bold: r4 above r0.

| Unseen task | θ | Set A (start code) | Set B (after edit 1) | Set C (after edit 2) | Set D (after edit 3) | Set E (after edit 4) | Mean A–E |
|---|---|---|---|---|---|---|---|
| Wordle hard | r0 (empty) | 0.57 | 0.47 | 0.78 | 0.61 | 0.59 | 0.60 |
|  | r4 (learned) | **0.82** | **0.91** | **1.00** | **0.76** | **0.79** | **0.86** |
| Hangman hard | r0 (empty) | 0.76 | 0.91 | 1.00 | 0.94 | 0.73 | 0.87 |
|  | r4 (learned) | **0.80** | **0.92** | 0.96 | 0.91 | **0.78** | **0.88** |
| Grow plant | r0 (empty) | 0.58 | 0.78 | 0.90 | 1.00 | 1.00 | 0.85 |
|  | r4 (learned) | 0.58 | **1.00** | 0.89 | 1.00 | 1.00 | **0.90** |
| ALFWorld | r0 (empty) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.81 |
|  | r4 (learned) | **1.00** | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** |
| Minesweeper | r0 (empty) | 0.89 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 |
|  | r4 (learned) | **1.00** | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** |
| Mastermind | r0 (empty) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
|  | r4 (learned) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 20 Questions | r0 (empty) | 0.22 | 0.30 | 0.22 | 0.20 | 0.22 | 0.23 |
|  | r4 (learned) | 0.11 | 0.30 | 0.22 | 0.20 | 0.11 | 0.19 |
| **Mean over 7** | r0 (empty) | 0.57 | 0.78 | 0.84 | 0.82 | 0.79 | 0.76 |
|  | r4 (learned) | **0.76** | **0.88** | **0.87** | **0.84** | **0.81** | **0.83** |

On Wordle hard, every r0 edit was rejected for writing seen answers into its word list, so r0 played sets B–E with its first version. r4's edits were never rejected: it starts from the shared letter solver component, whose word list makes memorising answers unnecessary.

## Table 3. Meta-training: score on the first problem set (H₀, before any edit) of each meta-training task, per round

| Round | DC | Hangman | BabyAI Open | Wordle 7 | BabyAI GoTo | Wordle 5 | SciWorld | Mean | Tasks added to θ |
|---|---|---|---|---|---|---|---|---|---|
| Round 1 (empty θ) | 0.22 | 0.22 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 0.75 | 6 / 7 |
| Round 2 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 3 / 7 |
| Round 3 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 0 / 7 (all at ceiling) |
| Round 4 | 0.89 | 0.25† | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.88 | 0 / 7 |

† The compose session was blocked by the API output filter, so the task started from the plain agent: in one probe trace the executor wrote a profane word in its own reasoning, and the proposer quoted it.

Caveat: during meta-training, leave-one-out keeps shared parts built partly from the task's own code, so meta-training start scores from round 2 on are optimistic. The meta-test (Tables 1–2) is not affected.

## Table 4. Opus cost (list-price equivalent)

| Method | Meta-training / search | Meta-test | Total | Performance (mean over 7 unseen tasks) |
|---|---|---|---|---|
| Meta-Harness, per benchmark (Wordle $17.7, Hangman $49.1, ScienceWorld $47.4; lower bounds) | ≥ $114.2 | $0 (frozen) | ≥ $114.2 (3 unseen tasks only) | 0.45 (3 tasks only) |
| Meta-Harness, global (iterations 3 and 4: $8.1 + $9.2; iterations 1, 2 and 5 timed out and recorded no cost) | ≥ $17.3 | $0 (frozen) | ≥ $17.3 | 0.59 |
| Harness² | – | $110.4 (streams the unseen tasks) | $110.4 | 0.44 |
| Meta-Skills | $49.7 (skill bank) | $204.4 (a harness built per problem) | $257.0 (all sessions; $2.9 not attributable to either phase) | 0.59 |
| ReCo, empty θ (r0) | $0 | $28.7 | $28.7 | 0.76 |
| **ReCo, learned θ (r4)** | $107.7 (inner loops $92.5, outer loop $15.2) | $22.3 | **$130.0** | **0.83** |

## Reading

1. ReCo (r4) has the best mean over the 7 unseen tasks (0.83 vs 0.59 for the strongest baselines, Meta-Skills and Meta-Harness global) and is best or tied on 6 of 7; Meta-Harness global is best on 20 Questions (0.29 vs 0.19). Its cost is comparable to the baselines.
2. Most of that lead comes from the inner loop itself: with an empty θ (r0) we already reach 0.76. Meta-learning adds 0.76 → 0.83 over sets A–E and 0.57 → 0.76 on set A.
3. Meta-learning helps most where the unseen task shares the bottleneck with meta-training tasks (Wordle hard: 0.60 → 0.86, higher on every set). On unseen families it gives a faster start (ALFWorld 0 → 1.0 on set A) but the same ceiling. It does not help when the bottleneck is the frozen model's own knowledge (20 Questions).
4. The learned start alone (r4 on set A, before any edit at meta-test) equals r0 averaged over sets A–E with its four edits (both 0.76).

