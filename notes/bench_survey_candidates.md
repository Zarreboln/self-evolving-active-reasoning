# Benchmark survey for the meta-learned harness experiments (2026-11-29)

Read-only survey. No experiments were run and no paid API was called. Papers and READMEs read are saved in
`papers/bench_survey/` (downloads only, nothing executed). Numbers below are copied from the cited source;
where a number is approximate or unverified it says so.

Setting assumed throughout: frozen Qwen3.5-9B (thinking off) plays; Opus writes and edits harness code; outer
loop over ~7 dev tasks; meta-test on held-out tasks and families; inner loop per task ~50 problems in 5 groups
plus 20 held-out problems.

## 1. Criteria

| | criterion | what "good" means |
|---|---|---|
| a | headroom | a 7–9B model with a reasonable harness is neither ≥0.9 after one edit nor ≈0 whatever the harness |
| b | the LLM must matter | no short deterministic program solves it; harness code can still help (memory, verification, search, state tracking, tools) |
| c | families | several related subtasks per family, controllable overlap or difficulty; procedural generation a plus |
| d | practicality | cheap, text-only, headless, permissive licence, ≥70 instances per subtask, train/held-out splits |
| e | comparability | used by related papers |
| f | **citable baselines** (added on request; weighted heavily) | published numbers for relevant baselines (Meta-Harness, Harness², Meta-Skills, ACE, GEPA, ReAct/official agents, other harness-evolution or memory methods) on a fixed, released split with a stated executor; best if the executor is an open ≤10B model we could adopt |

## 2. What the baseline papers actually evaluate on (criterion f)

This is the binding constraint, so it comes first. Checked from the PDFs in `papers/` (2026-11-29).

| method | benchmarks | executor(s) | open ≤10B executor? |
|---|---|---|---|
| Meta-Harness (2603.28052) | online text classification (LawBench, Symptom2Disease, USPTO-50k + 9 OOD sets), math with retrieval, TerminalBench-2 | GPT-OSS-120B (classification), GPT-OSS-20B (math selection), Claude Haiku 4.5 (TB2) | no (GPT-OSS-20B is 21B total, ~3.6B active) |
| Harness² (2610.14224) | WorkBuddy-Bench, JobBench, Harvey Legal Agent Benchmark | Gemini 3.5 Flash, GLM-5 etc. | no |
| Meta-Skills (2609.38143) | Harness-Bench (106 tasks, 95 test), NewtonBench (324, 292 test) | Gemini-3.6-Flash, Qwen3.8-Flash (API), GPT-OSS-120B; builder GPT-5.6-Sol | no |
| ACE (2510.04618) | AppWorld (test-normal/challenge), FiNER, Formula, DDXPlus | DeepSeek-V3.1 | no (but EvoHarness-RL re-ran ACE on ALFWorld/WebShop with Qwen3-8B, below) |
| GEPA (2507.19457) | HotpotQA, IFBench, HoVer, PUPA (+AIME in later version) | Qwen3-8B, GPT-4.1-mini | **yes, Qwen3-8B**; single-turn prompt optimisation, not interactive |
| OO-Harness (2610.28380) | AutomationBench, Workspace-Bench, Toolathlon-GYM | Claude Sonnet 5 | no |
| **Harness-R1 (2608.02276)** | **ALFWorld (6 families), WebShop, DBBench** | **Qwen3.5-9B, target thinking disabled, T=0, max 4096 output tokens** | **yes, exactly our executor** |
| EvoHarness-RL (2608.05446) | ALFWorld (valid_seen, 140), WebShop, WebArena | Qwen3-8B (+ Claude Opus 4.6 / GLM-5 / GPT-5 frontier rows) | yes, Qwen3-8B |
| SkillOS (2605.06614), EASE (2609.36746), HDSO (2606.22330) | ALFWorld, ScienceWorld (EASE), WebShop | Qwen3-8B frozen executor | yes, Qwen3-8B |
| HarnessForge (2606.01779) | ToolHop, RestBench-TMDB, APIBank, SearchQA (HotpotQA+2Wiki) | Qwen3-4B, Qwen3-8B; meta-agent GPT-5.5 | yes, Qwen3-8B; tool/QA, not active reasoning |

Citable rows found (all success %, success@1):

- **Harness-R1, Table 1, Qwen3.5-9B thinking off.** ALFWorld per family (Pick / Look / Clean / Heat / Cool / Pick2 / All):
  default harness 75.8 / 66.7 / 16.9 / 28.8 / 9.2 / 47.5 / 40.6; ReAct 43.4 All; Self-Refine 39.0; frontier models
  prompted as one-shot harness engineers: GPT-5.5 43.2, GLM-5.2 45.0, Qwen3.5-397B 41.2, DeepSeek-V4-Pro 41.0,
  Kimi-K2.6 41.4, Gemini-3.5-Flash 35.4; Harness-R1 53.2. WebShop success: default 31.2, Harness-R1 42.2. DBBench:
  default 61.0, Harness-R1 65.3. Test split: ALFWorld 500 tasks (all 109 of the official new_std split + 391
  stratified from train_valid, seed 20260614; per family, inferred from the percentages, 99/42/77/73/87/122);
  WebShop indices 0–499 (goal seed 233); DBBench standard 300-task test. Code: github.com/DeepExperience/Harness-R1
  (Apache-2.0). "Frontier model as harness engineer" is the closest published analogue of "Opus edits the harness
  once" — useful as the zero-meta-learning baseline.
- **EvoHarness-RL, Table 1, Qwen3-8B, ALFWorld valid_seen 140** (Pick/Look/Clean/Heat/Cool/Pick2/Avg): ReAct 47.8,
  ExpeL 50.7, ACE 51.4, Dynamic Cheatsheet 52.1, ReasoningBank 56.2 (from SkillOS), MemP 47.9, SkillOS 61.2,
  EvoHarness-Base 56.4 (inference-time), GRPO 66.4, EvoHarness-RL 95.0 (trained). WebShop SR: ReAct 12.0, ACE 3.2,
  Dynamic Cheatsheet 5.2.
- **EASE, Table 1, Qwen3-8B, ScienceWorld score:** no memory 24.9, AWM 24.3, ReasoningBank 25.7, MemP 26.4,
  SkillOS 30.6, EASE 31.5. The ScienceWorld split and task count are not named in the main text (only "100-task
  stream" for efficiency); must be confirmed from their code before citing.
- **GEPA, Qwen3-8B:** HotpotQA / IFBench / HoVer / PUPA with GEPA, MIPROv2, GRPO baselines (DSPy splits).
- Zero-shot base-model numbers only (no harness methods): BALROG leaderboard (Qwen2.5-7B), TALES (Qwen2.5-7B,
  Llama-3.1-8B), KORGym, TextGames, QuestBench, AR-Bench Table 6. These are useful for "official agent" rows but
  are on other executors, so we would re-run the official agent with Qwen3.5-9B anyway (as already done in
  `docs/official_baselines.md`).

**The conflict, stated plainly.** The only settings with harness-method baselines on an open ≤10B executor are
ALFWorld, WebShop, DBBench, ScienceWorld (Qwen3-8B, split unclear) and single-turn QA/tool sets (GEPA,
HarnessForge). None of the active-reasoning / hypothesis-elimination tasks that carry our bottleneck-transfer
finding (Wordle, Mastermind, GuessWho, Circuit, DC, 20Q, QuestBench, TextWorldExpress) has any published
harness-evolution number. Meta-Harness, Harness², Meta-Skills and OO-Harness never used a ≤10B executor and never
used a text game, so they **cannot be cited on any candidate here**; citing them means running them. ALFWorld is
also exactly where our ceiling and code-solver problems were found (pick-and-place reached 1.0 after one edit, and a
scripted expert solves all six families), so (f) pulls directly against (a) and (b).

## 3. Candidates

Scores: ++ strong, + ok, – weak, –– fails. "In mb" = already adapted in `multibench/mb/benches/`.

| # | benchmark | a headroom | b LLM matters | c families | d practical | e used | f citable | in mb |
|---|---|---|---|---|---|---|---|---|
| 1 | ALFWorld | + (Clean/Heat/Cool/Pick2), –– (Pick/Look) | – | + (6 types) | ++ | ++ | ++ (Harness-R1 exact executor; Qwen3-8B table) | yes |
| 2 | WebShop | ++ (31%) | + | –– (one task) | + (needs search server, ~GB data) | ++ | ++ (Harness-R1; EvoHarness-RL) | no |
| 3 | DBBench (AgentBench) | + (61%) | + | – (query types only) | + (MySQL docker) | + | + (Harness-R1) | no |
| 4 | ScienceWorld | + | + | ++ (10 topics, 30 tasks) | + (JVM) | ++ | + (EASE/SkillOS Qwen3-8B, split unverified) | yes, all 30 |
| 5 | TextWorldExpress | + | – to + | ++ (8 games, params, train/dev/test folds) | ++ (Apache, fast) | + (TALES, BALROG-TW) | – (zero-shot only) | no |
| 6 | TextArena (extra games) | mixed | – (puzzles) to + (word games) | + | ++ (MIT) | + | – | 7 games |
| 7 | BALROG (BabyAI, TextWorld, BabaIsAI, Crafter, MiniHack, NetHack) | + BabaIsAI/Crafter; –– NetHack/MiniHack | + | + | + | ++ | – (leaderboard zero-shot, Qwen2.5-7B) | BabyAI |
| 8 | AR-Bench (DC, SP, GN) | + DC; GN code-solvable; SP metric flawed | ++ DC/SP | – (3 unrelated tasks) | + (needs responder LLM) | + | – (Table 6 zero-shot, other models) | yes |
| 9 | MT-Puzzles (Circuit, MovieRec) | + | – (rule oracle, code-solvable) | – | ++ (CC-BY) | – | – | yes |
| 10 | BoxingGym | + | – (numeric fitting in code) | + (10 envs) | ++ (MIT) | + | – | yes (11) |
| 11 | QuestBench | + (Logic-Q, Planning-Q 40–50% for frontier) | + GSM-Q, – Logic/Planning | + (4 sets, paired GSM-Q/GSME-Q) | ++ (Apache, thousands) | + | – | no |
| 12 | clembench | + | ++ (dialogue semantics) | + (Wordle / +clue / +critic, Taboo, ...) | – (few instances per experiment; regenerate) | + | – | no |
| 13 | Reasoning Gym | + (difficulty knobs) | –– (generators contain solvers; single-turn) | ++ (100+ generators, 10 categories) | ++ (Apache) | ++ (RLVR) | – | no |
| 14 | KORGym | – (Qwen2.5-7B ≈0 on most games) | –– (Sudoku, 2048, Minesweeper) | + | – (no licence file; 50 seeds) | + | – | no |
| 15 | TextGames | + easy/medium, –– hard | – (parse then solve) | + (8 games × 3 levels, 1000 each) | + (CC-BY-SA) | – | – | no |
| 16 | NewtonBench | + | – (symbolic regression in code) | ++ (12 domains × 2 difficulty axes) | + | + (Meta-Skills uses it) | – (only API executors) | no |
| 17 | tau2-bench | + (~20% airline, third-party) | ++ | + (3 domains) | –– (LLM user simulator; airline 50 tasks) | ++ | – (no ≤10B official rows) | no |
| 18 | AppWorld | –– (open 33B 1.8%) | ++ | + | – (heavy) | ++ (ACE) | – (DeepSeek-V3.1) | no |

Not kept: Jericho / TextQuests (one game = one instance), DiscoveryWorld (≈5 seeds per task, frontier agents fail),
Agentick (repo not found; GPT-5-mini 0.31 → floor for 9B), LMRL-Gym (old, 20Q oracle is a fine-tuned T5), lmgame-Bench
(few games, mostly code-solvable), TextCraft (recipe tree in the observation → recursive solver), Enigmata
(single-turn, solver per generator).

### Notes per candidate

1. **ALFWorld** (MIT). 6 task types; train ~3.5k games, valid_seen 140, valid_unseen 134. Our adapter uses train for
   search. 7–9B: Harness-R1 default 40.6 All (Qwen3.5-9B), our ReAct 0.58 on pick valid_unseen. Code-solvability
   **high**: a handwritten expert solves all families; our pick-and-place hit 1.0 after one edit. Headroom is real on
   Clean/Heat/Cool for prompt-level methods but probably not for an Opus-written code harness. Effort: none
   (adapted); matching Harness-R1 needs their 500-task list and runtime.
2. **WebShop** (MIT/Princeton). 12k instructions, 1.18M products; standard test = first 500. Qwen3.5-9B 31.2
   success (Harness-R1), Qwen3-8B ReAct 12.0 (EvoHarness-RL; different prompt). LLM matters (attribute matching in
   product text); code helps (search refinement, constraint checklist). No family structure. Effort: medium (search
   engine + data, ~3 GB; Java Lucene).
3. **DBBench** (AgentBench, Apache). 300 test, 4.8k train; SQL over given tables. 61.0 default. LLM matters (NL→SQL);
   code helps (schema inspection, verification). Families only by query type (select/insert/update). Effort: medium
   (MySQL container).
4. **ScienceWorld** (Apache). 10 topics, 30 tasks, official 50/25/25 variation split. Variation counts differ a lot
   (approximate, verify with `get_variations`): matter tasks ~30 each (too few for ≥70), test-conductivity ~900,
   find-* ~300, use-thermometer ~540, friction-named ~1.4k; grow-plant 126 (we have 33 test). TALES zero-shot:
   Qwen2.5-7B 12.6, Llama-8B 15.7; ours: test-conductivity 0.33, grow-plant 0.21. LLM matters for the knowledge
   tasks (classification, lifespan, conductivity guesses); procedure-only tasks can be scripted. Effort: none.
5. **TextWorldExpress** (Apache). CookingWorld, TWC (commonsense placement), CoinCollector, MapReader, Arithmetic,
   Sorting (with units), SimonSays, PeckingOrder; parametric difficulty and train/dev/test folds; unlimited seeds.
   TALES zero-shot TWX avg: Qwen2.5-7B 45.6, Llama-8B 50.3. Code-solvability: high for Coin/MapReader (BFS over
   parsed exits), medium for Cooking (recipe given), low for TWC (needs commonsense on held-out objects) and Sorting
   (unit knowledge). Same engine and surface across games with different bottlenecks: the cleanest
   "same surface, different bottleneck" source. Effort: low–medium (pip + JVM, new adapter ~150 lines).
6. **TextArena** (MIT, 0.7.x). ~100 envs; single-player ones besides those adapted: Sudoku, LightsOut, FrozenLake,
   Sokoban, RushHour, TowerOfHanoi, FifteenPuzzle, PegJump, Slitherlink, Cryptarithm, LogicPuzzle, Crosswords,
   WordLadder, WordSearch, SpellingBee, Countdown, Bandit, Secretary, ThreeCardMonte; two-player semantic games
   (Taboo, Codenames, WordChains, DontSayIt) need a second model. Puzzles are code-solvable; word games depend on
   vocabulary (code with a word list also wins). Effort: low (same adapter as `tagames.py`).
7. **BALROG** (MIT). Qwen2.5-7B leaderboard: BabyAI 14.0, Crafter 16.4, TextWorld 3.9, BabaIsAI 12.5, MiniHack 0,
   NetHack 0 (naive agent). BabaIsAI (rule manipulation, ~40 level templates with variations) is a genuinely
   different bottleneck; Crafter needs long-horizon memory. Effort: low for TextWorld/BabaIsAI via BALROG wrappers.
8. **AR-Bench** (in mb). DC 0.45 zero-shot (ours); GN 0.02 zero-shot but proactive_cot 79/79 → code-solvable;
   SP F1 mostly measures answer length (our A4 analysis). DC is the best "LLM must matter" task we have.
9. **MT-Puzzles** (in mb). Circuit open-weight tier 9.3 circuit-wise accuracy (paper); rule oracle → a harness
   can enumerate gates. MovieRec is linear preference elicitation → regression in code.
10. **BoxingGym** (in mb). Numeric experimental design; a scipy fit does most of the work. Discovery (explaining to
    a novice) needs the LLM but is judged by another LLM.
11. **QuestBench** (Apache). Logic-Q, Planning-Q (Blocksworld), GSM-Q, GSME-Q; task = pick the one missing variable
    to ask about. Frontier models 40–50% on Logic/Planning, high on GSM. Logic-Q and Planning-Q are formal and
    parsable → code-solvable; GSM-Q requires reading word problems. GSM-Q vs GSME-Q is a ready-made
    "same bottleneck, different surface" pair (same problems, words vs equations). Single-turn unless wrapped as
    ask-then-answer. Effort: low.
12. **clembench** (MIT). wordle / wordle_withclue / wordle_withcritic, taboo, referencegame, privateshared,
    codenames, textmapworld, adventuregame, guesswhat. Wordle vs Wordle-with-clue is a ready-made "same surface,
    different bottleneck" pair (the clue adds semantic inference). Instances per experiment are small; generators
    exist. Effort: medium.
13. **Reasoning Gym** (Apache). 102 generators. Excellent families and difficulty knobs, but almost every task is
    a short algorithm (the generator itself solves it) and single-turn → fails (b) by construction. Only
    list_functions / ACRE (induction) and zebra / knights-knaves with paraphrased clues would survive.
14. **KORGym** (no licence file in repo). 51 games; Qwen2.5-7B normalised avg 8, most games 0.00 (paper Table 4,
    7–11). Qwen3.5-9B is far stronger, so unknown; puzzles are code-solvable.
15. **TextGames** (CC-BY-SA). Qwen2.5-7B single/3-turn: easy 18–38 / 24–70, hard ≈0–3. Constraints are templated →
    parse-then-solve in code.
16. **NewtonBench** (used by Meta-Skills). Interactive law discovery with altered laws, 12 domains, two difficulty
    axes. Families are excellent; but data fitting is code work, and Meta-Skills numbers are on API executors.
17. **tau2-bench** (MIT). Needs a strong user simulator (a 9B user changes the benchmark); airline only 50 tasks.
18. **AppWorld** (Apache). 7–9B near floor (no Qwen ≤10B leaderboard entry; DeepSeek-Coder-33B 1.8%).

## 4. Proposed suites

Bottleneck labels used for the designed pairs: **E** candidate-set elimination under feedback; **X** exploration
with memory under partial observability; **K** the model's own world knowledge; **P** reading natural-language
constraints into a structure then checking; **Q** choosing questions for a free-text responder.

### Suite A — "Citable core" (maximises f)

Executor: Qwen3.5-9B, thinking off, T=0, 4096 output tokens (Harness-R1's setting). Secondary executor run with
Qwen3-8B for the ALFWorld valid_seen and ScienceWorld rows.

- Dev (7): ALFWorld Pick, Clean, Heat (family ALF); WebShop (family WEB); ScienceWorld test-conductivity,
  find-living-thing (family SCI); DBBench split A (select queries).
- Test (7): ALFWorld Cool, Pick2 (seen family, new subtask); ScienceWorld use-thermometer, find-animal (seen family);
  DBBench split B (insert/update); WebShop held-out instructions; ALFWorld Look (42 tasks only — below 70).
- Designed pairs (weak, honestly): same bottleneck **X**, different surface: ALFWorld Pick (find object among
  receptacles) ↔ ScienceWorld find-animal (find object across rooms). Same surface, different bottleneck: ScienceWorld
  find-living-thing (**K**) ↔ ScienceWorld test-conductivity (procedure + measurement).
- Directly citable: Harness-R1 Table 1 (default harness, ReAct, Self-Refine, six frontier one-shot harness
  engineers, Harness-R1) on ALFWorld per family, WebShop, DBBench; EvoHarness-RL / SkillOS rows (ExpeL, ACE,
  Dynamic Cheatsheet, ReasoningBank, MemP, SkillOS) on ALFWorld valid_seen for Qwen3-8B; EASE rows on ScienceWorld
  for Qwen3-8B (after confirming the split).
- What must match exactly: executor and decoding (Qwen3.5-9B, thinking off, T=0, 4096 tokens; Qwen3-8B with the
  same thinking setting those papers used — not stated in EASE, check code); the exact test task lists (Harness-R1
  seeds 20260614 / goal seed 233 / DBBench standard 300; EvoHarness-RL valid_seen 140); step limits; metric =
  success@1 (Reflection's success@2 is not comparable); the starting harness (their "default harness" runtime, not our
  ReAct seed, or gains are not comparable); and the protocol: our harness must be frozen before the test list, adapted
  only on their training/validation partitions. Our inner loop (50 problems with edits) is more adaptation budget than
  a one-shot frontier engineer patch; report the Opus budget next to theirs.
- Weaknesses: (a)/(b) conflict — ALFWorld is scriptable and we already saw a 1.0 ceiling; an Opus code harness may
  beat Harness-R1 by writing a solver, which reviewers will discount. Mitigation: use Harness-R1's hook interface
  in hint/block mode (no force_action) as the harness space for this suite and report the code-action share.
  (c) only four benchmarks, so leave-one-family-out has 3–4 folds and only one or two truly unseen families. Does not
  test the active-reasoning bottleneck story at all.

### Suite B — "Bottleneck pairs" (tests the main finding; weak on f)

- Dev (7): Wordle hard5 and Mastermind hard (**E**); GuessWho (**E** with a responder); TextWorldExpress CoinCollector
  medium (**X**); BabyAI Open (**X**); TextWorldExpress TWC medium (**K**); AR-Bench DC (**Q**).
- Test (7): Circuit Decoding (**E**, new surface); 20 Questions pooled (same Q&A surface as GuessWho, bottleneck **K**);
  TWX MapReader (same surface as CoinCollector, bottleneck = planning on a given map); TWX TWC hard / ScienceWorld
  find-animal (**K**, new surface); QuestBench GSM-Q (**Q**-style missing-information, new family); clembench
  Wordle-with-clue (same surface as Wordle, adds **K**); BabaIsAI (new bottleneck, control family).
- Designed pairs: same bottleneck, different surface — Mastermind ↔ Circuit (both **E** with rule feedback);
  CoinCollector ↔ BabyAI Open (**X**, rooms vs grid). Same surface, different bottleneck — GuessWho ↔ 20Q;
  CoinCollector ↔ MapReader ↔ TWC; Wordle ↔ Wordle-with-clue.
- Citable: only official/zero-shot agent numbers on other executors (TALES TWX 45.6 for Qwen2.5-7B, BALROG BabyAI /
  BabaIsAI for Qwen2.5-7B, QuestBench, AR-Bench Table 6). Every harness-method baseline must be run by us.
- Weaknesses: fails (f). Mastermind, Circuit, CoinCollector, MapReader, BabyAI are code-solvable, so (b) holds only
  for GuessWho, 20Q, TWC, DC, GSM-Q, Wordle-with-clue. Needs a code-only screen before committing (meta_learning_plan
  §3.4: drop if code makes ≥90% of actions or one-shot score is near ceiling).

### Suite C — "Anchor + pairs" (recommended compromise)

Run Suite B's design for the transfer claim, and add Suite A's ALFWorld and WebShop as **anchor tasks** whose only
role is to put our method next to published numbers.

- Dev (7): Wordle hard5 (**E**), GuessWho (**E**/Q), TWX CoinCollector (**X**), TWX TWC medium (**K**), AR-Bench DC (**Q**),
  ALFWorld Clean+Heat (anchor, **X**+procedure), WebShop (anchor, **E**-like attribute matching over a product set).
- Test (7): Circuit (**E**), 20Q (**K**, same surface as GuessWho), TWX MapReader (same surface as Coin), ScienceWorld
  find-animal (**K**), QuestBench GSM-Q (new family), ALFWorld Cool+Pick2 (anchor, seen family), DBBench (anchor,
  unseen family).
- Designed pairs: Wordle ↔ Circuit and (tentatively) WebShop ↔ GuessWho for **E** across surfaces; GuessWho ↔ 20Q and
  CoinCollector ↔ MapReader ↔ TWC for same surface, different bottleneck.
- Citable: Harness-R1 Table 1 on ALFWorld (Clean, Heat, Cool, Pick2), WebShop, DBBench with Qwen3.5-9B — same
  matching requirements as Suite A. The game half has no citable harness baselines; report against our own
  official-agent runs (already done for most) and one re-run baseline (Meta-Harness official code) only if budget
  allows.
- Weaknesses: two halves answer different reviewer questions; a reviewer may say the citable half is the scriptable
  half. The adaptation protocol must be identical across halves, and on the anchors it must also fit Harness-R1's
  "fixed before test" protocol, so the online inner loop runs on their training partition, not on the test list.

## 5. Next steps (no cost incurred yet)

1. Confirm Harness-R1's released code reproduces the 500-task ALFWorld list and the "default harness"; confirm
   EASE's ScienceWorld split and Qwen3-8B thinking setting.
2. Code-only screen (Opus writes a harness with LLM calls forbidden) on every Suite B/C game task; ≈$1 per subtask
   per meta_learning_plan §7 — needs the user's OK before spending.
3. Adapters needed: TextWorldExpress (low–medium), QuestBench (low), WebShop and DBBench (medium), clembench Wordle
   variants (medium). Everything else is in `multibench/mb`.
