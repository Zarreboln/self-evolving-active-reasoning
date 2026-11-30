# Matching Harness-R1 (arXiv 2608.02276) so we can cite its numbers

Written 2026-11-29. Repo cloned (read only, nothing executed) to
`~/Desktop/ar_harness/ext/harness_r1/`, commit `2b3f125` (2026-10-11).
Paths below are relative to that clone unless they start with `paper:` (= line in
`papers/bench_survey/txt/harness_r1_2608.02276.txt`) or `mb/`.

## 0. The one thing to get right first

**Table 1's Harness-R1 and frontier-editor rows are not "one harness evaluated on the test set".**
They are per-batch and transductive: the 500/500/300 test tasks are cut into 50/50/30
consecutive batches of 10; for each batch the frozen target is run with the default harness,
the batch's failures are packed into one prompt, the editor writes **one patch for that
batch**, and the patch is rerun on **the same 10 tasks**. The table number is the pooled
success over all batches (invalid patch = baseline reward kept). Sources:
`reproduction/alfworld_e0/README.md:1-25` ("50 consecutive batches of 10"), README.md:265-267
("fixed-batch run-patch-rerun"), paper:§3.1 Eq. 1, `reproduction/*/data/summary.json`.
One sample per batch, editor temperature 0, no rerun-based selection, no iteration
(`reproduction/alfworld_e0/README.md:43-48`).

The held-out protocol (Fig. 4a / Table F.1) is the only setting where one patch is
applied to unseen tasks.

So our method, to be cited against Table 1, must run the same per-batch, one-shot,
no-feedback protocol. Anything that sees reruns of the batch before submitting
(our usual evolve loop) is selection on the test tasks and must not be put in those rows.

## 1. What is released

| Item | Released? | Where |
|---|---|---|
| ALFWorld 500 test tasks, exact order | yes | `data/alfworld/test_set.json` (key `mixed`, 500 game paths under `json_2.1.1/`) |
| ALFWorld per-task baseline and patched reward (Table 1) | yes | `reproduction/alfworld_e0/data/tasks.jsonl` (index, game_file, baseline_reward, effective_patched_reward) |
| ALFWorld 50 engineer prompts (verbatim system+user, incl. failure packet) | yes | `reproduction/alfworld_e0/data/engineer_inputs.jsonl` |
| ALFWorld 50 raw outputs, 43 valid patches | yes | `reproduction/alfworld_e0/outputs/<batch>/` |
| WebShop test tasks | yes (indices 0-499 of goal list seeded with 233, 1,181,430-product catalog) | `reproduction/webshop_e0/data/tasks.jsonl` (instruction, manifest, baseline/patched reward); `docs/WEBSHOP_MAIN_TABLE.md:1-60`; price-map hash there |
| WebShop seeding fix | yes | `reproduction/webshop_e0/fixes/webshop_goal_seed.patch`, `.../tasks/webshop/webshop.patch` (upstream WebShop rev 64fa2a5) |
| DBBench 300 test tasks | yes | `data/dbbench/standard.jsonl` (300 lines: 100 INSERT, 100 UPDATE, 100 select-type) |
| DBBench / WebShop engineer inputs, outputs, patches | yes | `reproduction/{dbbench,webshop}_e0/` |
| Held-out evidence task ids (10 per bench per seed) | yes | `examples/heldout_generalization/results.json` `evidence_task_ids` (indices into the same test sets) |
| Held-out patches (Harness-R1, Qwen3.5-397B, DeepSeek-V4-Pro) | yes, 23 of 27 | `examples/heldout_generalization/<editor>/seed<S>/<bench>.json` |
| Held-out per-seed baseline/patched counts | yes (counts only) | `results.json` per_seed.held_out |
| Held-out engineer prompts / packets | **no** | — |
| Held-out per-task baseline or patched rewards | **no** | — |
| Frontier-editor (GLM, GPT-5.5, ...) prompts/settings/patches for Table 1 | **no** (only paper says "same task set") | — |
| ReAct / Self-Refine / Reflection rollouts | **no**; agent code only | `code/life-harness/AgentBench/src/client/agents/{react,self_refine,reflection,episode_reflexion}_http_agent.py` |
| Engineer checkpoints | yes (HF `ShaoShuai0605/Harness-R1`) | README.md:165-181 |

### ALFWorld test set composition (checked by script)

500 unique games: 109 from `valid_unseen` + 391 from `train` (paper:982 says "all 109 tasks
from the official new_std split and a stratified 391-task sample from train_valid", seed
20260609 per `docs/BENCHMARK_SETUP.md:64-69`). Note: ALFWorld's `valid_unseen` has 134 games;
`new_std` keeps 109 of them.

| family | total | valid_unseen | train | baseline % (recomputed) | Harness-R1 % |
|---|---|---|---|---|---|
| pick_and_place_simple (Pick) | 99 | 9 | 90 | 75.8 | 77.8 |
| look_at_obj_in_light (Look) | 42 | 18 | 24 | 66.7 | 81.0 |
| pick_clean_then_place (Clean) | 77 | 5 | 72 | 16.9 | 58.4 |
| pick_heat_then_place (Heat) | 73 | 27 | 46 | 28.8 | 43.8 |
| pick_cool_then_place (Cool) | 87 | 29 | 58 | 9.2 | 34.5 |
| pick_two_obj_and_place (Pick2) | 122 | 21 | 101 | 47.5 | 39.3 |
| All | 500 | 109 | 391 | 40.6 (203) | 53.2 (266) |

These recomputed numbers equal Table 1 exactly, so `tasks.jsonl` is the Table 1 run.

## 2. The default harness (target side)

Runtime: their fork of AgentBench, `code/life-harness/AgentBench/src/server/tasks/alfworld/task.py`.
Evaluation turns all built-in Life-Harness modules off (`--harness-enabled` not passed:
`scripts/harness_r1_batch_debug.py:1299-1304`, `:376-380`), so "default harness" = the plain
AgentBench ALFWorld loop:

- **System prompt**: `task.py:346-349` (AgentBench "Interact with a household..." text + 2-line
  reminder). No few-shot examples: `get_prompt` (`task.py:351`) is never called; the
  `prompts_path` file is loaded but unused.
- **First user message**: `"Here is your task. " + obs + " AVAILABLE ACTIONS: " + "\n".join(admissible)`
  (`task.py:440`, `:361-363`). The first paragraph of the reset text (the TextWorld banner) is
  dropped (`task.py:429`).
- **Action interface**: OpenAI function calling. One tool `take_action(action: str)`
  (`scripts/harness_r1_batch_debug.py:383-399`). Only the first tool call is used (`task.py:558`).
  The target server must return structured `message.tool_calls` (README.md:269-277); the client
  also rescues Qwen-Coder XML / JSON tool text in content (`src/client/agents/http_agent.py:136-176, 441-450`).
- **Action parsing**: first line, lowercased; exact match to admissible, else the admissible
  command with the highest BLEU (> 0.01) is used (`utils.py:21-48`). Practically every action is
  mapped onto an admissible command.
- **Observation**: tool message = observation + `" AVAILABLE ACTIONS: "` + full admissible list
  every turn (`task.py:684-688`); "You arrive at loc N. " prefix removed (`utils.py:16-19`).
- **History**: full conversation, no window (`http_agent.py:411-425` sends all messages).
- **Step limit**: 50 loop iterations (`max_step=50`, `evaluation_settings.json`). A turn with no
  tool call, a malformed call, or a hook block **uses one of the 50 iterations without an env
  step** (`task.py:525-553`, `:671-678`, `:643-647`).
- **Early stop**: if the last 3 raw outputs are identical (after > 3 steps) the episode ends as
  failure (`task.py:794-799`).
- **Success**: TextWorld `info['won']` at done; reward 1/0 (`task.py:681`, `:801-809`,
  `calculate_overall` `:293-327`).
- **Env build**: `AlfredTWEnv` subclass, `eval_out_of_distribution`, `domain_randomization: False`,
  `goal_desc_human_anns_prob: 0.0`, seed 42 (`environment.py:38-51`,
  `configs/base_config.yaml`). ALFWorld code pinned to git `a5d3476e65e3` and game data from
  ALFWorld release 0.2.2 `json_2.1.1` (`tasks/alfworld/Dockerfile`). TextWorld version follows
  that commit's requirements (not pinned in this repo; check on install).

WebShop default: 20 rounds, goal seed 233, success = reward >= 1.0
(`reproduction/webshop_e0/data/evaluation_settings.json`, `tasks/webshop/task.py:891`); tools
`search_action` / `click_action`. DBBench default: AgentBench DBBench, 20 rounds, manual MySQL 8,
success = `is_correct` by AgentBench's `DBResultProcessor` (`tasks/dbbench/task.py:143, 469-502, 1005`).

### Target decoding (evaluated target, all Table 1 rows)

| setting | value | source |
|---|---|---|
| model | Qwen3.5-9B, vanilla | paper:§4.1 |
| temperature | **0** | paper:934 (B.4), `eval_alfworld_patches.py:340-341` hard-codes 0.0 |
| top-p | server default | `reproduction/alfworld_e0/README.md` Key Settings |
| max tokens | 4096 | B.4, evaluation_settings.json |
| thinking | **off** (`chat_template_kwargs={"enable_thinking": false}`) | B.4, evaluation_settings.json |
| tool_choice | auto | same |
| seeds / repeats | 1 run (Table 1); Fig 4b ablation uses 3 reruns; Fig 4a uses 3 evidence seeds | paper:§4.5, results.json |

The "opened thinking block" and temperature 0.7 in the paper are about the **engineer**, not the
target: the engineer runs with thinking on and a `<think>\n` assistant prefill
(paper App. A.1 / A.3, B.4 "Engineer thinking: Enabled"); 0.7 / top-p 0.95 is the GRPO **training
rollout** temperature of the engineer (paper B.2). At evaluation the engineer uses temperature 0,
top-p 1, 12,288 max tokens (B.4, evaluation_settings.json).

## 3. The edit surface (what the engineer may change)

Patch = one JSON object `{benchmark, description, actions:[...]}` inside `<patch>...</patch>`;
the only allowed action is `add_code_hook {hook, code}` (`scripts/harness_r1_patch.py:357-371`,
`:431-443`). Four hooks, each `def hook(ctx, nb)` (ctx read-only copy, nb per-episode dict):

| hook | when | allowed return |
|---|---|---|
| `on_init` | before first decision | `{"skills":[{"text"}] (<=5), "tool_hint"}`; skills appended to system prompt as "Some tips that may help for this task:", tool_hint appended to the `take_action` description (`task.py:458-484`) |
| `make_pre_hint` | before every target call | `{"message"}` injected as a user message (`task.py:503-518`) |
| `on_before_action` | after target proposes, before env | `block_and_prompt` (message, step consumed), `rewrite_action`, `force_action` (`task.py:614-647`, `:379-404`) |
| `on_post_step` | after env feedback | `inject_hint`, `force_action` (= next action) (`task.py:740-755`, `:406-423`) |

Effect kinds per hook are enforced in `src/server/harness/code_runner.py:30-34, 325-367`.
DBBench v1: guidance and blocking only, no SQL rewrite / forced commit (paper App. C).

Sandbox rules (`code_runner.py`): <= 8000 chars per hook, <= 1200 AST nodes, <= 5 helper
functions, string literals <= 700 chars, return text cut to 900 chars; no import, while, lambda,
class, with, raise, global, nested def, underscore names, getattr/eval/exec/open/type/...;
only `math`, `re`, `SequenceMatcher` and a small builtin set; `try` only with `except Exception`;
ALFWorld strings and forced actions may not contain numbered instances ("sinkbasin 1") unless the
forced action is in the current admissible list; 0.05 s and 2000 traced lines per call, any
error = no effect (`code_runner.py:105-114, 136-212, 269-323, 379-388`).
Prompt-level contract for ALFWorld (`alfworld_life_multihook_v1`, `harness_r1_patch.py:1305-1380`):
2 to 4 hooks, each at most once, under 9000 chars total.

ALFWorld ctx contents (`task.py:45-146`): `observation, admissible, output, step, max_step,
remaining_steps`, `action.{raw, normalized, final_action, in_admissible}`,
`state.{nothing_happens_count, repeated_observation_count, repeated_action_count,
invalid_action_count, remaining_steps}`, `task.{task_type, target_type, destination_type}`,
`predicates.*` (5 booleans), `history.{last_actions (<=6), last_observations (<=4)}`, and a
`world` snapshot from their `WorldModel` (`src/server/harness/alfworld.py:270-560`, updated in
`post_step_monitor` `:875-920`): current_location, inventory, object_at, visited, unvisited,
target_found, target_location, placed_count, placed_items, placed_locations, lamp_location.

Engineer input: verbatim in `engineer_inputs.jsonl`. Failure packet for Table 1 = at most 4
failed traces of the batch, lowest reward first, observations cut to 350 chars, assistant text to
200 chars, ~12k tokens (`reproduction/alfworld_e0/data/evaluation_settings.json` trace_packet;
`scripts/harness_r1_trace_packet.py:289-291`). DBBench: up to 4 failures, 26k chars evidence.
Invalid output (parse/validation failure, or the 12,288-token cap: 7 of 50 ALFWorld batches) =
no patch, baseline reward kept, never regenerated.

## 4. Held-out protocol (Fig. 4a, Table F.1)

- Per benchmark and seed, 10 tasks of the **test set** that failed under a fresh no-patch run
  are the evidence; ids are in `results.json`. Seeds 20260720/21/22.
- Each editor writes one patch per benchmark from those 10 failures; the patch is applied to
  the other 490/490/290 test tasks (pooled 1,270). Metric: pooled pass-rate change vs a no-patch
  run on the same held-out tasks; mean ± sample std over 3 seeds. Invalid patch = 0 delta.
- Reported: Harness-R1 +8.92 ± 1.50 pp (per bench: WebShop +9.12, ALFWorld +11.16 ± 4.85,
  DBBench +4.83); Qwen3.5-397B −4.33 ± 2.52; DeepSeek-V4-Pro −0.42 ± 3.58.
- The held-out baseline is a **different run** from Table 1: ALFWorld 208/490 held-out
  (= 208/500, 41.6%, also quoted in App. H.3) vs 203/500 in Table 1; WebShop 158 vs 156;
  DBBench 184 (183 for seed 22) vs 183. Seed 20260721's ALFWorld evidence includes task 158,
  which succeeded in the Table 1 baseline: temperature-0 reruns are not bit-stable.
- Not released: the packet format for 10 traces (whether all 10 are shown or the 4-trace cap
  applies), and the editors' decoding settings. "10 failures" is all we know.

## 5. Our ALFWorld adapter vs theirs (`mb/benches/alfworld.py`, `mb/harness/react.py`)

| aspect | ours now | Harness-R1 | change to match |
|---|---|---|---|
| test tasks | `valid_unseen`, all 134, per family (`alfworld.py:30`) | 500 from `test_set.json` (109 valid_unseen + 391 train) | add a split that reads their `test_set.json` in order |
| contamination | our `search` split = ALFWorld `train` | 391 of their test games are `train` games | any harness evolved on our ALFWorld search split has seen their test games: do not use it for tier (b) on their tasks; exclude those 391 from search for this study |
| env wrapper | `textworld.gym` + `AlfredDemangler(), AlfredInfos, AlfredExpert`, max_episode_steps 50 | `AlfredTWEnv.init_env` with `eval_out_of_distribution`, no domain randomization, seed 42 | verify the demangler gives the same object numbering (shuffle off) and the same TextWorld version; drop the expert wrapper (harmless but not theirs) |
| initial text | raw reset text incl. banner | banner paragraph removed, "Here is your task." prefix, full admissible list appended | copy |
| system prompt | generic "text game ... `Action: <action>`" (`react.py:16-18`) | AgentBench ALFWorld instruction (`task.py:346-349`) | copy verbatim |
| action channel | free text, last `Action:` line | function call `take_action`; no call = wasted step + "You MUST call the take_action tool" message | need a tool-calling chat (our `mb/llm.py` returns content only) and a vLLM server with tool parser on for Qwen3.5 |
| action mapping | none: unmatched text goes to env ("Nothing happens") | BLEU nearest admissible | copy `process_action` |
| admissible list | shown only if <= 60 commands, comma-joined | always, newline-joined, every turn | copy |
| history | last 16 exchanges | full | copy |
| step accounting | 50 env actions | 50 loop iterations incl. no-tool / blocked turns | copy |
| early stop | none | 3 identical raw outputs = fail | copy |
| decoding | temperature 0.7, max_tokens 8192, thinking off at server | temperature 0, max_tokens 4096, thinking off per request | set 0 / 4096 |
| success | TextWorld `won` | `won` | same |

## 6. Plan for tier (a): same edit surface, same protocol

**Recommended route: reuse their runtime, replace only the editor.** Tier (a) is defined as
"edits restricted to what Harness-R1's engineer may change", which is exactly their patch JSON.
The cleanest match is to run their AgentBench task workers and `eval_*_patches.py` with
`PATCH_SOURCE_ROOT` (README.md:291-297: "generation and rerun can be split"), feeding patches
our Opus editor produced from their verbatim `engineer_inputs.jsonl`. Then prompt, packet,
validator, sandbox, ctx and env are theirs by construction and only the editor differs. Before
running any of it: review `harness_r1_batch_debug.py`, `local_agentrl_controller.py`, the
Dockerfiles and `agentrl-worker` (pip), and run it inside a container on ORCD, not on the Mac.

**Port route (if we must stay inside `mb`).** Add, outside `mb/evolve/` (do not touch it or
`mb/llm.py` while the current run uses them):
1. `mb/benches/alfworld_hr1.py`: split = their `test_set.json` in order; env built like
   `environment.py`; initial text and observation processing as in section 5.
2. `mb/harness/hr1_default.py`: the default loop of `task.py:425-809` (system prompt, tool call,
   BLEU mapping, 50-iteration accounting, 3-repeat stop, full history, temp 0, 4096 tokens), with
   the four hook call sites and the same effect semantics, and a port of `WorldModel` +
   the history/state counters so ctx has the same keys.
3. A tool-calling chat function in a new file (sends `tools`, returns `tool_calls`).
4. Vendor `code_runner.py` and the `normalize_patch` / `require_code_hook_only_patch` part of
   `harness_r1_patch.py` (Apache-2.0) as the validator, unchanged.
5. Gate: run the no-patch baseline 500 tasks on our serving stack; it should land near
   203/500 (40.6%) with per-family numbers close to section 1. If it is off by more than ~3 pp,
   we cannot put our rows next to theirs; report deltas against our own baseline only.

**Editor contract in tier (a)** (both routes):
- Input: the verbatim system+user messages from `engineer_inputs.jsonl` (built from their
  baseline traces). Better still, rebuild packets from our own baseline with
  `harness_r1_trace_packet.py` settings above, since the patch is scored against our baseline;
  report which one was used.
- Output: one `<patch>` JSON, add_code_hook only, 2-4 hooks (ALFWorld/DBBench), validated by
  their validator; invalid = no patch, never regenerated.
- One sample per batch, no rerun feedback, no tools that execute the env, no access to other
  batches' results. Opus with thinking allowed (their engineer thinks too); record tokens.
- Rerun the same 10 tasks once, temperature 0. Score = pooled success over all batches, invalid
  batches keep baseline reward. ALFWorld 50 batches, WebShop 50, DBBench 30 = 130 editor calls.
- What this row is: a frontier model prompted as editor, i.e. the same category as the
  GLM-5.2 / GPT-5.5 rows (best Avg 48.8) and directly comparable to Harness-R1 (53.6).

**Matched-budget held-out variant (Fig. 4a):**
- Run our own no-patch baseline once on all 1,300 test tasks (needed for both the packet and
  the delta).
- For each seed in {20260720, 20260721, 20260722} and benchmark, take the published 10 evidence
  ids. If one of them succeeds in our baseline, keep the published ids anyway and note it
  (closest to "same evidence"); build the packet from those traces with their packet builder.
- Opus writes one patch per benchmark per seed (9 calls), same validator and invalid policy.
- Apply to the other 490/490/290 tasks, temperature 0, one rerun. Report pooled Δ pp over 1,270,
  mean ± sample std over 3 seeds, plus per-benchmark Δ and Valid x/9, as in Table F.1.

**Tier (b)** (full-code edits) is reported in a separate table: same tasks, same baseline,
same target decoding, same per-batch or held-out protocol and the same one-shot / no-feedback
budget if it is to be placed next to their numbers; any variant that uses reruns or multiple
candidates is labelled as such and not compared against Table 1 rows.

## 7. Gaps and blockers

1. **WebShop and DBBench adapters do not exist in `mb`.** WebShop needs the full 1.18M-product
   catalog, a JDK + pyserini index, and the seeding fix; DBBench needs MySQL 8. Without them we
   can only cite the ALFWorld column, not Avg. or the pooled 1,270 held-out number.
2. **Tool calling.** Their target acts through `take_action` tool calls; our chat path returns
   text only and our vLLM setup is not known to have a tool parser on for Qwen3.5. Their
   `scripts/probe_openai_tool_calls.py` describes the check.
3. **Baseline reproducibility.** Their own reruns differ by ~1 pp (203 vs 208 on ALFWorld). Our
   serving stack (vLLM vs their SGLang, different hardware) needs its own baseline; the 40.6%
   gate in section 6 decides whether citing their absolute rows is honest.
4. **Not released:** frontier-editor settings and patches for Table 1, ReAct/Self-Refine/Reflection
   rollouts, held-out packets and per-task results. We can cite those rows but not re-derive them.
5. Reflection is success@2 (two episodes) and must not be ranked against one-episode rows.
6. Train/test overlap: 391 of their ALFWorld test games are ALFWorld `train` games, which are our
   ALFWorld `search` split.
7. Running their runtime means running untrusted code; review and containerise first. GPU and
   paid API (Opus) are needed for any of this; nothing was run today.
