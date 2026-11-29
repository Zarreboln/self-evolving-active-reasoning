# Meta-learning the harness library: plan for discussion (2026-11-28)

## 1. Claim

A frozen code model (Opus) adapts a harness to a new task: it composes a first harness, then edits it while playing.
How well it adapts depends on what it is given. We meta-learn that, the state θ, across many tasks so that
adaptation on held-out task families starts higher and improves faster. Neither the code model nor the playing
model (Qwen3.5-9B) is trained.

- **Learner** = Opus + θ.
- **Inner loop** = adapt to one task: probe, compose, then K online edits.
- **Outer loop** = update θ from how well the inner loop went on meta-training tasks.
- **Meta-test** = held-out tasks, with θ frozen.

The outer objective is the post-adaptation performance, not "what earlier tasks have in common". That is what makes
it meta-learning rather than transfer: the current tree is distilled for commonality and never sees how new tasks
fare with it.

## 2. What θ contains

| part | content | learned? |
|---|---|---|
| fixed protocol | interface (`run_episode(env, chat)`), files to hand in, rules (no instance answers, no task names, replay test must pass) | no; written by us, minimal and neutral |
| code library | skeletons and modules distilled from earlier tasks' harnesses | yes |
| node cards | per node: what it does, when it applies, **when it does not** (negative transfer seen), interface and slots, evidence | yes |
| playbook | how to use the library: when to reuse and when to write; how to pick and combine nodes; how to edit online (what to read first, fixes that kept working) | yes |

The fixed protocol plays the role of SGD in MAML: the update rule we do not learn. Everything about *how to use*
the files lives in the playbook and the node cards, so it can be learned.

## 3. Fixes before any of this (from the 2026-11-28 audit)

1. **Neutral protocol.** One compose prompt for every condition; conditions differ only in θ. No "use what you know
   about games of this kind" for one side and "adapt only, no new strategies" for the other.
2. **No solution in the task description.** The describe step writes only the structure profile (multiple choice);
   no free-text "what it takes to solve it", no examples that state an algorithm.
3. **Strict traces in online edits.** Strip the game's end-of-episode answer and partial-score lines from every trace
   an editor reads (ours and Harness²'s), or declare the setting as online learning with full feedback. Report both if
   affordable.
4. **Tasks that code cannot solve.** Screen candidate subtasks from the 17-benchmark suite: write each harness once
   (≈ $1 each) and measure the code-action share and the score. Drop tasks where code makes ≥ 90% of the actions or
   the one-shot score is already near the ceiling.
5. **Report per method**: code-action share and Qwen calls per episode next to every score; audit every harness for
   test answers.

## 4. Task splits

- **Meta-train**: development tasks the outer loop learns from (several families).
- **Meta-val**: a few further tasks used only to accept or reject an outer update.
- **Meta-test**: held-out tasks, including families absent from meta-train; touched once, with θ frozen.

Each task has its own problem splits: probe (3), adaptation stream (groups of problems in a fixed order), and for
meta-train tasks a separate held-out set to score the adapted harness.

## 5. Meta-training

Per round:

1. **Inner loop on each meta-train task, leave one out.** Hide the task's own nodes and cards from θ (as if new),
   then probe → compose from θ → K edits over K+1 groups. Record the adaptation curve, the nodes used, every edit
   proposal and the final harness.
2. **Outer update (one Opus session).** It reads all episodes of the round: curves, which nodes and playbook rules were
   used, where negative transfer happened, which edits fixed what. It edits θ: adds, fixes or removes nodes; writes
   applicability and non-applicability on cards; updates the playbook. Same sandbox, same rules, no task names or
   answers.
3. **Acceptance.** Run the inner loop on meta-val with the old and the new θ; keep the new θ only if the mean
   adaptation score (area under the curve) rises by more than the noise. This is Meta-Harness's frontier rule, one
   level up.

3 to 5 rounds.

## 6. Meta-test and controls

Same Opus, same inner loop, same budget; only θ changes.

| condition | θ |
|---|---|
| empty | protocol only |
| distilled | current tree, minimal playbook (no outer loop) |
| hand-written | current tree + a playbook we write |
| **meta-learned** | after the outer loop |
| flat + meta-learned | same, but the library without hierarchy |

External baselines: Meta-Skills (learns builder skills; the closest), Harness² with a development library (not
empty), Meta-Harness with its official code.

**Metrics**: score of the first group (start), area under the adaptation curve, last group, Opus cost, Qwen calls per
episode, code-action share, rate of negative transfer (composed start below the base agent).

## 7. Budget (list-price Opus, rough)

- Screening tasks: ≈ $1 per candidate subtask.
- One meta-train round on 7 tasks: compose ≈ $1 + 4 edits × ≈ $0.6 per task ≈ $24, outer update ≈ $5, meta-val ≈ $10:
  ≈ $40. Four rounds ≈ $160.
- Meta-test, 5 conditions × 7 tasks × ≈ $3.5 ≈ $120.
- Qwen time on ORCD; proposer sessions move to ORCD (Apptainer sandbox) first.

## 8. Open questions

1. Which tasks: the current 14 games, or screened open-ended subtasks (preferred), or both?
2. Inner budget: K edits and group size (now K = 4, groups of 4 to 10 problems).
3. What the outer loop may change: code, cards and playbook; or cards and playbook only (code stays distilled)?
4. Acceptance rule: meta-val AUC beyond noise, or always accept?
5. Strict traces only, or both strict and full-feedback?
6. Is the online edit procedure itself part of θ (a learned edit playbook), or fixed?
7. Positioning against Meta-Skills: we learn code and its usage jointly, across families, with the adaptation curve as
   the objective; they learn builder skills with the end score.

## 9. Risks

- θ overfits to the meta-train families; meta-test must include unseen families.
- On familiar tasks Opus's own knowledge dominates and hides θ (the reason for screening).
- Small groups make curves noisy; use enough problems per group or repeat streams.

## 10. Formal version (2026-11-28): theta from empty — `mb/evolve/meta_learn0.py`

- theta r0 is empty: no components, no admitted games, empty structure tree and playbooks. Round 1's composes are
  written from nothing (the one-shot baseline is round 1's start).
- Per development task: support = 20 search problems (probe 3, then 17 in 3 groups with an edit before groups 2 and
  3); query = 20 selection problems played once by the final version.
- Admission gate (code, not the model): a task's adapted harness enters theta only if its query score beats the base
  agent's query score on the same problems.
- Outer session per round rewrites theta: components distilled from the admitted harnesses (each shared by >= 2
  games, generalised over their differences), cards (when to use, when not), structure tree, both playbooks;
  `changes.md` gives the evidence. Node code must pass the static check or it is not imported.
- 4 rounds. Meta-test: theta frozen, deploy3 B --simple on the 7 new tasks, with r0 (empty) and r4.
- Prompts are neutral (section 3); compose sees the whole library, no numeric retrieval.
