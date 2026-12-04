# Meta-Learning Reusable Harness Components for Fast Adaptation to New Tasks

**Zining Liu** — Massachusetts Institute of Technology

The code around a frozen language model (its harness: prompts, how the history is kept, control flow,
tools) can be improved automatically, but existing methods search a new harness for every task, or share
either a whole harness or only text lessons across tasks. Tasks usually overlap only in part. This project
meta-learns **reusable harness components**, so that a new task can start well and adapt fast. We call the
method **ReCo** (reusable components).

## Research questions

1. **Retention**: what to keep from earlier harnesses, and at what level?
2. **Composition**: how to choose the right components, and compose them for a new task?
3. **Adaptation**: how should the composed harness change while the task is played?

## Method

- **θ (files only)**: a **component library**, where each component is code plus a description (when to use
  it, which tasks share it), organised by how many tasks share it (all, some, few); **start guidance** for
  composing a harness; **edit guidance** for editing it.
- **Meta-training** (7 tasks, 4 rounds). Inner loop, for each task: compose H₀ from θ, then adapt ×4 (play
  about 10 episodes, then edit the code). Outer loop: read all 7 tasks and update θ. After round 4, θ is frozen.
- **Meta-test** (unseen task, θ frozen): probe (play 3 episodes, describe the task), compose H₀ from similar
  tasks and components in θ, adapt ×4, score (mean over all episodes, played online).
- Qwen3.5-9B (small, frozen) plays; Claude Opus 5.5 via Claude Code writes all code. Nothing is trained.

**Tasks.** Meta-training: Wordle 5, Wordle 7, Hangman, BabyAI GoTo, BabyAI Open, SciWorld (test-conductivity),
DC (AR-Bench). Unseen (meta-test): Mastermind, ALFWorld, 20 Questions, Minesweeper (new benchmarks); Wordle
hard, Hangman hard, Grow plant (new subtasks of seen benchmarks).

**Methods compared.** Official agent; Meta-Harness per benchmark and Meta-Harness global; Harness²;
Meta-Skills; ReCo with empty or learned θ, with no edit or 4 edits. All use the same frozen Qwen3.5-9B and
episodes; the baselines run from their released code.

## Results

- **Main results** (7 unseen tasks, all methods, cost): [notes/results_main.md](notes/results_main.md).
  ReCo with learned θ and 4 edits has the best mean (0.83) at $130.
- **What meta-training evolved in θ, round by round**: [notes/theta_evolution.md](notes/theta_evolution.md).
- **Which components each unseen task reused**: [analysis/subcomponents/](analysis/subcomponents/)
  (`subcomp_flow.png`: task → component → ability; `component_catalog.png`: what each component does).
- **Official agents**: every task's own benchmark default agent, unchanged:
  [docs/official_baselines.md](docs/official_baselines.md).
- **Experiment design** (tasks, phases, budgets, compared methods, rules): [notes/exp_b_design.md](notes/exp_b_design.md).
- **Running the GPU workers**: [notes/RUNBOOK_gpu_workers.md](notes/RUNBOOK_gpu_workers.md).

## Layout

| Path | Contents |
|---|---|
| `multibench/mb/benches/` | One interface for 17 benchmarks and 101 subtasks (rules and scoring as in each benchmark's official code) |
| `multibench/mb/official/` | Scripts that run each benchmark's default agent (with only the adapter code added) |
| `multibench/mb/evolve/` | Code for meta-training and meta-test: candidates run in an isolated subprocess, static checks, a check against copying answers, evaluation and export |
| `sandbox/` | Docker sandbox for the model that edits the code (Claude Code): it sees only its own workspace and can reach only the Anthropic API |
| `notes/` | Pre-registration, experiment results, method formulas, the check of official agents, the schedule, paper notes |
| `meta/arbench_mh/` | The AR-Bench DC and SP environments, imported by the adapters |

## Earlier project

The MAS.S62 active-reasoning project (Meta-Harness on AR-Bench, with Yangzi Sun) is kept in full under
the tag [`mas-s62-ar-report`](../../tree/mas-s62-ar-report).

## Third-party code

See [THIRD_PARTY.md](THIRD_PARTY.md).
