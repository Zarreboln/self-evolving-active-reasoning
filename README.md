# Meta-Learning Reusable Harness Components for Fast Adaptation to New Tasks

**Zining Liu** — Massachusetts Institute of Technology

The code around a frozen language model (its harness: prompts, how the history is kept, control flow,
tools) can be improved automatically, but existing methods search a new harness for every task, or share
either a whole harness or only text lessons across tasks. Tasks usually overlap only in part. This project
meta-learns **reusable harness components**: pieces of executable code, each with a card saying when to
use it, organised by how widely tasks share them. We call the method **ReCo** (reusable components).
It asks three questions:

1. **What to keep**: which parts of earlier harnesses are worth keeping, and at what level.
2. **How to compose**: how a new task, including one from a benchmark not seen before, builds its first
   harness from these components.
3. **How to adapt**: how the composed harness is edited while the new task is played.

The executor (Qwen3.5-9B) is frozen and nothing is trained; Claude Opus 5.5 writes the code.

## Status

- **Main results** (7 new tasks, all methods, cost): [notes/results_main.md](notes/results_main.md).
- **What meta-learning learned, round by round**: [notes/theta_evolution.md](notes/theta_evolution.md).
- **Official default baselines**: every task is run with its own benchmark's default agent, unchanged.
  Results: [docs/official_baselines.md](docs/official_baselines.md).
- **Baseline methods**: Meta-Harness (one harness per benchmark, and one harness for all tasks),
  Harness² and Learning Meta-Skills, each run from its released code.
- **Experiment design** (tasks, phases, budgets, compared methods, rules): [notes/exp_b_design.md](notes/exp_b_design.md).

## Layout

| Path | Contents |
|---|---|
| `multibench/mb/benches/` | One interface for 17 benchmarks and 101 subtasks (rules and scoring as in each benchmark's official code) |
| `multibench/mb/official/` | Scripts that run each benchmark's default agent (with only the adapter code added) |
| `multibench/mb/evolve/` | Code for harness evolution: candidates run in an isolated subprocess, static checks, a check against copying answers, evaluation and export |
| `sandbox/` | Docker sandbox for the model that edits the code (Claude Code): it sees only its own workspace and can reach only the Anthropic API |
| `notes/` | Pre-registration, experiment results, method formulas, the check of official agents, the schedule, paper notes |
| `meta/arbench_mh/` | The AR-Bench DC and SP environments, imported by the adapters |

## Earlier project

The MAS.S62 active-reasoning project (Meta-Harness on AR-Bench, with Yangzi Sun) is kept in full under
the tag [`mas-s62-ar-report`](../../tree/mas-s62-ar-report).

## Third-party code

See [THIRD_PARTY.md](THIRD_PARTY.md).
