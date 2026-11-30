# Code-only screen: which candidate subtasks a pure-code harness solves

Run 2026-11-29 (EST evening; 2026-11-30 UTC). Script: `multibench/mb/screen_codeonly.py`.
Results per session: `~/evo_b_runs/codeonly_screen/<session>/` (`harness.py`, `NOTES.md`, `cost.json`,
`scores.json`, `proposer.jsonl`); probes in `~/evo_b_runs/codeonly_screen/probes/`; per-episode records on
ORCD under `~/orcd/pool/ar_harness/codeonly/runs/r1/`.

## Why

A subtask that a short deterministic program solves does not test a meta-learned harness for a frozen LLM:
the search writes a solver and the model stops mattering (last run: Mastermind, Minesweeper, ALFWorld
pick-and-place reached 1.0). Such subtasks are dropped from the next test suite.

## Protocol

1. **Probes** (ORCD CPU, mit_quicktest, 22:01-22:05 EST): per subtask, 2 random-player and 1 expert
   (adapter oracle) episodes on **selection** instances, written as readable traces.
2. **One Opus session per game** (claude-opus-5-5, `sandbox/run_proposer.py`, same Docker sandbox as the
   compose sessions; 20-min cap; no retries were needed). Workspace: the probes, the adapter source,
   `core.py`, a crash test whose `chat` raises. Task: `harness/harness.py` with `run_episode(env, chat)`
   that never calls `chat` (stdlib + numpy, embedded data allowed). Sessions 03:05-03:29 UTC, 2 at a time.
   Games with several subtasks (twc, clemwordle, mastermind, boxinggym, sciworld, babyai) had one session
   for all of them.
3. **Evaluation** (ORCD CPU, mit_quicktest; random 22:06-22:11, code 22:21-22:24 and 22:31-22:34 EST):
   first 30 **search** instances (fewer where the split has fewer), `chat` raises and is counted, env seen
   through a proxy exposing only the public TextEnv interface, harness source checked for private
   attributes / introspection / file, network, subprocess use (all 20 passed). Random baseline =
   `mb/verify.py`'s random player on the same instances. 0 errors, 0 model calls, 0 harness exceptions
   in every cell.
4. **Class**: code-solvable >= 0.8, partly 0.3-0.8, needs the model < 0.3 (mean score; BoxingGym accuracy
   goals on `raw_score`, the accuracy).

Environment roles: 20Q and Guess Who's gamemaster = Jev (as in `mb/screen.py`); DC's suspects and the
clembench critic = `smoke.stub_responder` (the chat model needs a GPU; none was used). DC is therefore a
lower bound for code.

## Results

| subtask | code-only | success | random | n | class | session USD | session min |
|---|---|---|---|---|---|---|---|
| twx_coin:hard | 1.00 | 1.00 | 0.53 | 30 | code-solvable | 0.27 | 1.1 |
| twx_mapreader:hard | 1.00 | 1.00 | 0.28 | 30 | code-solvable | 0.25 | 1.0 |
| twx_twc:medium | 0.76 | 0.50 | 0.44 | 30 | partly | 0.69 | 2.9 |
| twx_twc:hard | 0.78 | 0.43 | 0.12 | 30 | partly | (shared) | |
| twx_cooking:medium | 1.00 | 1.00 | 0.16 | 30 | code-solvable | 0.51 | 2.0 |
| twx_arithmetic:tales | 1.00 | 1.00 | 0.00 | 30 | code-solvable | 0.20 | 0.8 |
| twx_sorting:tales | 0.83 | 0.83 | 0.00 | 30 | code-solvable | 0.18 | 0.7 |
| clemwordle:plain | 0.72 | 1.00 | 0.00 | 30 | partly by rule; effectively code-solvable (a) | 0.61 | 6.5 |
| clemwordle:withclue | 0.29 | 1.00 | 0.00 | 30 | needs the model (a) | (shared) | |
| clemwordle_critic:withcritic | 0.29 | 1.00 | 0.00 | 30 | needs the model (a) | (shared) | |
| circuit:all | 1.00 | 1.00 | 0.00 | 30 | code-solvable | 0.32 | 1.3 |
| movierec:all | 0.95 | 0.53 | 0.44 | 30 | code-solvable | 0.29 | 2.2 |
| guesswho:all | 1.00 | 1.00 | 0.50 | 4 | code-solvable | 0.37 | 1.4 |
| guessnumber:hard | 1.00 | 1.00 | 0.62 | 10 | code-solvable | 0.14 | 0.4 |
| mastermind:hard | 1.00 | 1.00 | 0.35 | 30 | code-solvable | 0.23 | 1.4 |
| mastermind:extreme | 1.00 | 1.00 | 0.26 | 30 | code-solvable | (shared) | |
| hangman:hard | 0.81 | 0.40 | 0.22 | 30 | code-solvable (borderline, 40% wins) | 0.54 | 3.4 |
| wordle:hard5 | 0.85 | 0.67 | 0.17 | 30 | code-solvable | 0.88 | 8.5 |
| twentyq:hard-things | 0.11 | 0.11 | 0.00 | 18 | needs the model | 0.37 | 1.6 |
| boxinggym:hyperbolic/direct | 0.98 acc | - | 0.38 | 30 | code-solvable (b) | 0.74 | 3.2 |
| boxinggym:survival/direct | 0.94 acc | - | 0.35 | 30 | code-solvable (b) | (shared) | |
| boxinggym:location/direct | 2.71 std. err (median -0.16) | - | 4.61 (median 0.95) | 30 | partly (c) | (shared) | |
| alfworld:look_at_obj_in_light | 1.00 | 1.00 | 0.03 | 30 | code-solvable | 0.27 | 1.2 |
| sciworld:boil | 0.42 | 0.21 | 0.00 | 14 | partly | 0.51 | 2.1 |
| sciworld:chemistry-mix-paint-secondary-color | 0.88 | 0.83 | 0.00 | 18 | code-solvable | (shared) | |
| babyai:balrog/putnext | 1.00 | 1.00 | 0.00 | 30 | code-solvable | 0.50 | 2.3 |
| babyai:balrog/pick_up_seq_go_to | 0.87 | 0.87 | 0.03 | 30 | code-solvable | (shared) | |
| dc:all | 0.73 | 0.73 | 0.27 | 30 | partly (d) | 0.36 | 1.3 |

Total Opus spend: **$8.22** (list-price equivalent `total_cost_usd` from the 20 session result lines;
budget was $40). Sessions took 0.4-8.5 min, none hit the cap.

(a) clembench's score is speed: plain pays 1/1/1/0.5/0.3/0.2 for a win at guess 1-6, the clue variants 1/n.
The harness wins every game (100%) and ignores the clue, so plain is near what any solver can reach,
while withclue/withcritic (critic stubbed) stay low only because a 1-2 guess win needs the clue. The
model's room there is the clue alone.
(b) The harness mostly answers the evaluation questions with the alternating 1,0,1,0,... pattern that the
probes' ground-truth labels follow (about 19 in 20 per the session's notes); it overrides the pattern only when its own fitted model is
>97% sure. This is a label-order leak in how these two goals produce their evaluation questions
(BoxingGym's own or our adapter's; not checked). As set up now, both goals are solved by code.
(c) Lower is better. The oracle (true answers) scores about -0.33; the code's median is -0.16 and 22/30
episodes are below 0, but a heavy tail (up to 48) drives the mean. Random: median 0.95.
(d) With stubbed suspects ("No") the harness scores 73% (chance 20%) from a keyword heuristic on the
suspects' introductions alone, so the case text leaks the culprit through how it is written.

## Reading

- Code solves (>= 0.8): all TWX except twc, circuit, movierec, guesswho, guessnumber, mastermind
  hard/extreme, hangman hard, wordle hard5, BoxingGym hyperbolic/survival (via the label pattern),
  ALFWorld look_at_obj_in_light, ScienceWorld paint, both BabyAI levels; clemwordle plain in effect.
- Partly: twx_twc medium/hard (commonsense placement table), ScienceWorld boil, BoxingGym location, DC.
- Needs the model: twentyq hard-things (open vocabulary); clemwordle withclue/withcritic only for the
  clue-driven speed.
- Caveats: one session per game, 20-min cap, no tuning against the real game, so these are lower bounds
  on what code can do. Small n for guesswho (4), guessnumber (10), sciworld boil (14), paint (18),
  twentyq (18) (the search split has no more).
