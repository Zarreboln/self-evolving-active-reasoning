# Benchmark and protocol survey: harness / scaffold / skill learning papers

Compiled 2026-11-29. Purpose: choose the next benchmark suite for the meta-learned soft-hierarchy harness paper (Opus outer loop, frozen Qwen3.5-9B executor, 7 dev tasks, held-out task families) so that the comparison is protocol-matched, and, per the newest instruction, so that baseline numbers can be **cited from published papers instead of re-run**.

Sources: PDFs in `~/Desktop/ar_harness/papers/` (older ones) and `~/Desktop/ar_harness/papers/bench_survey/` (new ones, text in `bench_survey/txt/`). Earlier close-reading notes in `notes/papers_harness_meta/` were reused for Meta-Skills, Harness², Harmony Harness, HarnessFlow, SkillX, SkillPyramid, ReGAL and The Last Harness. Everything below is taken from the paper text; "not stated" means the text was searched and nothing was found. Section/table numbers are the paper's own.

## ID check on the list you gave

All IDs on your list resolve to the paper you meant. Nothing is wrong, with these clarifications:
- Meta-Harness = arXiv 2603.28052, first author Yoonho Lee (Stanford). Correct.
- Learning Meta-Skills 2609.38143: full title is "Learning Meta-Skills for Agent Harness Design in Test-Time AI4AI".
- Harness² 2610.14224: full title adds "for an Open World".
- OO-Harness 2610.28380: first author Gaotang Li (UIUC + Google Cloud AI Research).
- BenchTrace 2605.29225 is a **benchmark** (reflection and controlled evolution), not a method.
- AdaptFlow had no ID on the list: it is **arXiv 2508.08053** (Zhu et al., Findings of EMNLP 2025).

---

## 1. Summary table

Abbreviations: HO-inst = held-out instances of the same benchmark; HO-fam = held-out task families/types; HO-bench = held-out benchmark; MH = Meta-Harness. "Small" = executor with 10B or fewer parameters.

| Paper (arXiv) | Benchmarks | Protocol | Executor (proposer) | Small-model numbers? | Baselines run | Code |
|---|---|---|---|---|---|---|
| Meta-Harness 2603.28052 | LawBench, Symptom2Disease, USPTO-50k; 9 OOD classification sets; IMO-level math (200); Terminal-Bench 2 (89) | HO-inst + 9 held-out datasets (classification); held-out models (math); TB2 search=test | GPT-OSS-120B / GPT-OSS-20B / Opus 4.6, Haiku 4.5 (Opus 4.6 in Claude Code) | No | ACE, MCE, GEPA, OpenEvolve, TTT-Discover, few-shot | TB2 artifact only |
| Meta-Skills 2609.38143 | Harness-Bench (106), NewtonBench (324) | HO-inst (~10% dev) | Gemini-3.6-Flash, Qwen3.8-Flash, GPT-OSS-120B (GPT-5.6-Sol) | No | native, no-skill builder, skill-delivery variants; no MH | partial |
| Harness² 2610.14224 | WorkBuddy, JobBench, LAB | stream, transductive; one JobBench to WorkBuddy transfer | Gemini 3.5 Flash, GLM-5 x OpenCode/Codex (Opus 4.8) | No | ReasoningBank, MH (offline), Harness Scaling | yes |
| OO-Harness 2610.28380 | AutomationBench (300/300), Workspace-Bench (288/100), Toolathlon-GYM (251/252) | HO-inst; one HO-app-family OOD test on Toolathlon | gemini-3.5-flash (Opus 4.8) | No | MH, AHE, AAH, best-of-K | no |
| Harness Learning TTA 2609.35738 | Reasoning Gym (26 families, 25 dev/75 test each); HotpotQA to MuSiQue, 2WikiMQA | **HO-fam and HO-bench** | Qwen3.5-4B (RG), Qwen3-8B solver (QA); proposer 4B, RL-trained | **Yes** | seed harness, base proposer, 35B teacher | not stated |
| STITCH 2609.38912 | SWE-bench Verified (100/100), Terminal-Bench 2 (44/45) | HO-inst; SWE to TB cross-benchmark primitives | GPT-5.6-Luna (GPT-5.6-Sol) | No | MH, MemoHarness, Codex CLI | not stated |
| ModularRSI 2609.14857 | evolve on 2,000 curated tasks; test TB2.0 (89), SWE-V (500) | **benchmark-disjoint**, 2x2 transfer matrix | DeepSeek-V4-Flash (same) | No | MH, AHE (re-implemented) | yes |
| Adaptive Auto-Harness 2606.01770 | PolyBench, CTF-Dojo, FutureX-Past | online stream | Sonnet 4.6 (Opus 4.6) | No | MH, GEPA, A-Evolve (ports) | yes |
| Multi-task Self-Evolving 2609.38372 | 5 in-dist (TB2.1, GAIA2, OfficeQA Pro, tau3 banking, SWE-Pro) + 5 OOD benchmarks | **one harness for 5 benchmarks; 5 HO-bench** | GLM-5.3, GPT-5.6 Sol/Luna (same) | No | seed, Codex, Claude Code | not stated |
| HarnessForge 2606.01779 | ToolHop, SearchQA, TMDB, API-Bank | HO-inst; TMDB and API-Bank are HO-bench | **Qwen3-4B/8B** + LoRA (GPT-5.5) | **Yes** | ADAS, AFlow, AgentSquare, MaAS, MermaidFlow, SFT, GRPO, RLOO | yes |
| HarnessTTT 2610.17370 | 11-14 single-problem discovery tasks | per-problem search | **Qwen3.5-9B** (same model + LoRA) | **Yes** | OpenEvolve, Finch, TTT-Discover, ThetaEvolve | not printed |
| Harness-R1 2608.02276 | WebShop (500), ALFWorld (500), DBBench (300) | HO-inst; 20 unseen executors | **Qwen3.5-9B** (9B editor, trained) | **Yes** | ReAct, Self-Refine, frontier editors | yes |
| EvoHarness-RL 2608.05446 | ALFWorld, WebShop, WebArena (50) | HO-inst (ALFWorld unseen) | Qwen3-8B/4B, **weights trained** | Yes (trained) | ReAct, ExpeL, DC, ACE, SkillRL, GRPO | page only |
| ACE 2510.04618 | AppWorld, FiNER, Formula, DDXPlus, BIRD | HO-inst | DeepSeek-V3.1 | No | ICL, MIPROv2, GEPA, DC | yes |
| SkillX 2604.04804 | BFCL multi-turn, AppWorld, tau2 | HO-inst; cross-agent | Qwen3-32B, Kimi-K2, GLM-4.6 | No | A-Mem, AWM, ExpeL | yes |
| SkillPyramid 2606.03692 | ALFWorld (unseen 134), ScienceWorld (unseen 211), WebShop (200), GAIA-Lite | HO-inst | DeepSeek-V3.2, GPT-4.1, Gemini 2.5 Pro, Qwen3-235B; 7B RoboEgo appendix | one row | ReAct, Reflexion, ExpeL, SkillNet, SkillX | yes |
| SkillOpt 2605.23904 | SearchQA, SpreadsheetBench, OfficeQA, DocVQA, LiveMath, ALFWorld (39/140/134) | HO-inst | GPT-5.x, **Qwen3.5-4B** (GPT-5.5) | **Yes** | GEPA, TextGrad, Trace2Skill, EvoSkill | yes |
| MetaDecomp 2611.33822 | ALFWorld (134 unseen), ScienceWorld (211) | HO-inst; cross-type; 8-benchmark fusion panel | **Qwen3-4B/8B, Qwen3.5-9B**, Qwen3.5-27B (GLM-5.3-Flash) | **Yes** | ReAct, AdaPlanner, MPO, AutoRefine, SkillOpt | on acceptance |
| AdaptFlow 2508.08053 | HotpotQA, DROP, HumanEval, MBPP, GSM8K, MATH-L5, AIME, OlympiadBench | HO-inst (re-clustered subtasks) | GPT-4o-mini (GPT-4.1) | No | ADAS, AFlow (quoted from AFlow), 7 manual workflows | yes |
| FlowBank 2606.11290 | MATH-L5, AMC, MBPP, DROP, MMLU-Pro | HO-inst | GPT-4o-mini (Qwen3-8B optimizer) | optimizer only | 13 incl. ADAS, AFlow, MaAS, ScoreFlow | page only |
| Meta-Agent Challenge 2606.04455 | AIME, HLE to GPQA-D, LiveCodeBench, SWE-V, TB-Pro to TB2.0 | dev and test differ; in 2 of 5 domains they are **different benchmarks** | **Qwen3-8B** (reasoning domains), Haiku 4.5 (agentic) | **Yes** | human scaffold, 39 meta-agent configs incl. Claude Code Opus 4.6/4.7 | yes |
| MemoHarness 2607.14159 | TB (18 test), LiveCodeBench, FinanceAgent; 6 transfer suites incl. Reasoning-Gym-Easy | HO-inst + cross-suite | GPT-5.3-Codex | No | Codex, Claude Code, OpenCode, Terminus | yes |
| StarHarness 2608.24804 | ITBench SRE (40), EnterpriseOps ITSM (103), AutomationBench Finance (100) | HO-inst with search/selection/holdout | GPT-5.4; Qwen3.5-27B transfer | No | GEPA, Codex, Pi | yes |
| Agent Optimizers Compound 2607.14004 | Terminal-Bench 2.0 hard (12 + 10) | two-phase continual | GPT-5.5 | No | GEPA, MH | artifacts |
| Rethinking harness eval 2607.12227 | TB2.1 (45/10/34), ARC-AGI-3, EdgeBench games | HO-inst with train/val/test | Opus 4.6, GPT-5.4(-mini) | No | parallel sampling, sequential refinement, AHE | org URL |
| Harmony Harness 2610.15150 | SecRepoBench, BaxBench; CWEval | HO-family (crash types) + cross-benchmark | gemini-3.6-flash | No | MH, DGM | no |
| HarnessFlow 2611.06254 | tau2, AppWorld, WebShop, BrowseComp+, SWE-V, BCB-Hard | HO-inst | GPT-5.4-mini | No | MH, Claude Code, Codex, OpenHands, Hermes | no |
| GRASP 2605.29668 | MedAgentBench (v1/v2), FHIR-AgentBench, AgentBench probes | HO-inst + **HO task types** + cross-benchmark | gpt-oss-120b etc. | No | ExpeL, SkillX, Evo-MedAgent | yes |
| AFTER 2606.23127 | 382 enterprise tasks, 6 roles, 22 skills | unseen tasks per role; cross-role, cross-model | panel incl. **Qwen3.5-9B, Gemma-4 E4B** | **Yes** | Codex, Hermes, Memento, MemP, EvoSkill | data on HF |
| MetaExp 2610.21492 | SpreadsheetBench, APEX-Agents, AutomationBench, SkillsBench | HO-bench (trains weights) | Qwen3.5-122B-A10B (trained) | No | EvoSkill, SkillGrad (quoted) | not stated |
| BenchTrace 2605.29225 | Jericho, ALFWorld, BabyAI, ScienceWorld, WebShop, travel | benchmark; Type-3 = cross-subtask | Qwen3-32B, GPT-4.1 | No | ReAct, Reflexion, MemRL, ReMem, AutoSkill | yes |
| ReGAL 2401.16467 | LOGO, Date, TextCraft, MATH, TabMWP | HO-inst; unseen TextCraft objects | **CodeLlama-7B/13B** to GPT-3.5 | **Yes** | primitive-only agent | yes |

---

## 2. Per-paper details with reuse information

For each paper: benchmark version and split, whether instance IDs are released, executor version, runs, budget, metric, and which baselines have numbers on that same setting.

### 2.1 Harness Learning Enables Generalizable Test-Time Adaptation (2609.35738, Zhang et al., v1 2026-09-28). Closest protocol.
- **Reasoning Gym.** 26 families with 25 dev and 75 held-out instances each (Table 3). The proposer is trained (SFT then RL) on 21 SFT families and 5 RL families. It is tested on families excluded from both phases: 21 families in the main figures, 26 including 5 hard ones. Each question has a canonical and a format-varied version.
- **QA.** Train on HotpotQA (2,000 train / 500 dev / 300 test from its train split; BM25 over 5.23M Wikipedia abstracts). Test on MuSiQue (500 dev / 299 test) and 2WikiMQA (500 / 300), both drawn from their dev splits (Table 21).
- **Models.** Reasoning Gym: Qwen3.5-4B is both proposer and solver. QA: Qwen3-4B proposer, frozen Qwen3-8B solver. The proposer is RL-trained, so this is weight training on the proposer side, not a frozen-model method.
- **Numbers.**
  - RG mean held-out score over 21 unseen families: base 0.32, RL 0.62, 35B teacher 0.56.
  - RG after 5 rounds on 24 families (Table 13), canonical / format-varied: base 0.593 / 0.498, multistep RL 0.701 / 0.649.
  - QA held-out EM (Table 23), seed to single-step RL mean: HotpotQA 0.39 to 0.41; MuSiQue 0.144 to 0.147; 2Wiki 0.25 to 0.31. MuSiQue reaches 0.27 after 10 rounds.
- **Budget.** RG: 8 independent proposals, or 5 rounds x 1 proposal kept if dev improves. QA: 4 runs x 10 rounds x 8 proposals; each round uses 6 feedback and 64 scoring questions.
- **Reuse.**
  - Instance IDs and seeds for the 25/75 Reasoning Gym draws are not stated, and code is not stated.
  - Only in-paper baselines exist (seed harness, base proposer, teacher). No MH, ACE or GEPA numbers on this setting.
  - The 5-round x 1-proposal adaptation is close in shape to our 5 groups x 10 problems.

### 2.2 Meta-Harness (2603.28052, Lee et al., v1 2026-03-30)
- **Classification.** LawBench, Symptom2Disease, USPTO-50k, with an OOD set of 9 datasets never seen in search (SciCite, FiNER, Amazon5, FPB, GoEmotions, Bank77, News, SciTail, TwHate; Table 5). Executor GPT-OSS-120B.
  - Test accuracy 48.6 vs ACE 40.9 vs zero-shot 27.4 (Table 2).
  - OOD average 73.1 vs ACE 70.2 (Table 5).
- **Math.** Search on 250 OlympiadBench + Omni-MATH problems (App. D says 88, which is inconsistent). Test on 200 IMO-level problems. Search executor GPT-OSS-20B; four held-out API executors at test.
- **TerminalBench-2.** All 89 tasks, used for both search and report.
  - Opus 4.6 scores 76.4; Haiku 4.5 scores 37.6.
- **Proposer and budget.** Claude Code with Opus 4.6. About 20 iterations and 60 harnesses; classification 20 x 2 candidates.
- **Cost.** "A few hours" wall-clock; no dollar figures.
- **Reuse.**
  - Split sizes for classification are not stated; only "50-100 examples" in App. D.
  - Most later papers re-implement MH (ModularRSI, AAH, OO-Harness, HarnessFlow, STITCH), and AAH's port is reduced. MemoHarness says no usable public implementation existed.
  - So "MH" numbers in other papers are not the original MH runs.

### 2.3 Learning Meta-Skills (2609.38143, Qian et al., v2 2026-10-01)
- **Benchmarks.** Harness-Bench (11 dev / 95 test) and NewtonBench (32 / 292), stratified ~10% dev. Held-out instances only; the authors say cross-dataset and unseen-family generalisation is future work (A.2-A.3).
- **Models.** Builder GPT-5.6-Sol. Targets Gemini-3.6-Flash, Qwen3.8-Flash, GPT-OSS-120B.
- **Numbers.** Macro averages: native 51.40, no-skill builder 56.36, full meta-skill bank 65.31 (Table 3).
- **Runs.** One run per condition, with paired bootstrap.
- **Reuse.**
  - Code is a partial release.
  - No MH, ACE or GEPA numbers.
  - Builder cost is not stated.

### 2.4 Harness² (2610.14224, Xu et al., v1 2026-10-09)
- **Benchmarks.** WorkBuddy (Code/Web/Office test 40/35/25), JobBench (34 test), LAB (100 test).
- **Protocol.** The library grows over the test stream; the harness is edited on the evaluated task itself (transductive). The only cross-domain evidence is JobBench to WorkBuddy library transfer.
- **Models.** Executors Gemini 3.5 Flash and GLM-5, under OpenCode or Codex. Proposer Opus 4.8.
- **Runs and metric.** 3 shuffled runs, mean (SD). Metric is the benchmark Avg/Score.
- **Numbers.**
  - WorkBuddy Gemini/OpenCode: base 72.4, ReasoningBank 73.4, MH 76.4, Harness Scaling 75.3, Harness² 77.5.
  - JobBench: base 31.5, MH 35.8, Harness² 36.0.
- **Cost.** Only token Pareto plots; no dollar figures.
- **Reuse.** The code is public, and MH, ReasoningBank and Harness Scaling all have numbers on this setting. But the executors are frontier models and the protocol is transductive, so it does not match a held-out-family claim.

### 2.5 OO-Harness (2610.28380, Li et al., v1 2026-10-20)
- **Benchmarks.** AutomationBench 300 discovery / 300 held-out; Workspace-Bench 288 / 100 (Lite-100); Toolathlon-GYM 251 / 252.
- **Models and budget.** Executor gemini-3.5-flash. Evolution agent Opus 4.8 for every method. Up to 40 iterations.
- **Runs.** 3 runs, mean +/- sd.
- **Numbers (Table 1).**
  - AutomationBench: base 61.62, MH 63.92, AHE 64.18, AAH 75.40, OO 77.41.
  - Workspace-Bench: base 25.45, MH 29.56, AHE 38.43, AAH 38.62, OO 39.48.
  - Toolathlon PASS: base 31.15, MH 33.45, AHE 36.23, AAH 34.32, OO 37.45.
- **OOD app-family test.** Train on 254 Toolathlon-GYM tasks, test on 49 original Toolathlon tasks with disjoint apps. OO falls back to base (59.18); MH drops to 44.90.
- **Cost.** Search hours only: MH 109.1 h vs OO 29.0 h.
- **Reuse.**
  - This is the setting with the most harness-search baselines (MH, AHE, AAH) on one shared configuration.
  - But the executor is gemini-3.5-flash, the OO-Harness code is not released, and the held-out instance IDs are not stated.

### 2.6 STITCH (2609.38912, Kuang et al., v1 2026-09-30)
- **Benchmarks.** SWE-bench Verified, 100 dev + 100 test random sample. Terminal-Bench 2, 44 dev + 45 test. k=2 attempts per task.
- **Models.** Actor GPT-5.6-Luna; the library is built by GPT-5.6-Sol.
- **Numbers.**
  - SWE pass@1: STITCH 80.5, MH 73.5, seed 73.0.
  - TB: STITCH 72.2, MH 55.6, seed 60.0.
- **Cross-benchmark transfer.** Primitives built on the other benchmark: TB 71.1 vs in-domain 72.2.
- **Reuse.** The sampled task IDs and the code are not stated, so the 100- and 45-task subsets cannot be reproduced.

### 2.7 ModularRSI (2609.14857, Wu et al., v2 2026-10-09)
- **Data.** Evolution uses 120 of 1,000 TB-related and 120 of 1,000 SWE-related curated tasks. Test is the full TB2.0 (89) and SWE-V (500), 3 rollouts each.
- **Metrics.** Acc, Pass@3, Pass^3.
- **Protocol.** Benchmark-disjoint, with a 2x2 transfer matrix and paired-bootstrap CIs (Table 9).
- **Models and budget.** Executor and evolver are both DeepSeek-V4-Flash-Preview. 3 epochs x 5 modules + 1 integration epoch; baselines get 16 epochs.
- **Numbers.**
  - TB2.0: base 47.57, MH 49.44, AHE 49.81, ModularRSI 52.43 (Table 6).
  - SWE-V: 73.40 to 76.40.
- **Reuse.**
  - Code and the curated datasets are public.
  - This is the cleanest benchmark-disjoint protocol with MH and AHE numbers, but the executor is not small.

### 2.8 Adaptive Auto-Harness (2606.01770, Liu et al., v3 2026-11-01)
- **Benchmarks.** Online streams with no train/test split: PolyBench (5,075), CTF-Dojo (261), FutureX-Past (503).
- **Models.** Solver Sonnet 4.6, evolver Opus 4.6.
- **Numbers.** PolyBench: AAH 80.9, MH port 50.8, GEPA port 13.4. CTF-Dojo: 50.2 vs MH 41.0.
- **Trap.** The baselines are reduced ports (GEPA without Pareto selection; MH with 1 candidate per cycle; App. C).

### 2.9 Multi-Task Self-Evolving Harnesses (2609.38372, Xu, v3 2026-11-20)
- **Setup.** One harness is shared by 5 benchmarks: TB2.1, GAIA2, OfficeQA Pro, tau3 banking, SWE-Bench Pro. Each has 60 train tasks plus a held-out set.
- **OOD.** Five benchmarks are fully held out: SWE-V (100), DeepSWE (53), BrowseComp-Plus (100), APEX-Agents (100), Claw-Eval (100).
- **Models and budget.** Solver and proposer are the same frozen model. 5 iterations x 60 tasks; edit budget on a cosine schedule.
- **Numbers.**
  - Held-out average with GPT-5.6 Sol: 55.69 to 60.64 +/- 0.38 over 3 runs. Codex 59.56.
  - OOD: 58.46 to 70.93, vs Codex 71.23.
  - GPT-5.6 Luna gets worse: 46.47 to 37.24.
- **Cost.** $23-$650 per stage-1 run; 12.6B input tokens across the whole paper.
- **Reuse.** This is the closest published design to "one shared harness, held-out benchmarks". But there are no MH or ACE numbers, and the code URL is not printed.

### 2.10 HarnessForge (2606.01779, Chen et al., v1 2026-06-01)
- **Test splits.** ToolHop 195, RestBench-TMDB 100, API-Bank 114, SearchQA (HotpotQA + 2Wiki; size not stated). The 3.8K training pool is disjoint from test. TMDB and API-Bank are used only for transfer, i.e. held out at benchmark level.
- **Models.** Qwen3-4B and Qwen3-8B, frozen base plus a LoRA co-trained per harness. Meta-agent GPT-5.5.
- **Numbers (Qwen3-8B).** ToolHop 54.87, SearchQA 42.83, TMDB 80.00, API-Bank 78.01. ADAS and AFlow rows exist for the 4B executor; ADAS ToolHop 40.00.
- **Reuse.**
  - Small executors with ADAS, AFlow, MaAS and MermaidFlow numbers.
  - But the method trains LoRA weights, the comparison mixes training and search methods, and the SearchQA test size is not stated.

### 2.11 HarnessTTT (2610.17370, Ma et al., v1 2026-10-12)
- **Tasks.** 11-14 single-problem discovery tasks: Erdős, AC1/AC2, CP26, Hadamard, AHC039/058, ADRS systems tasks.
- **Models.** Executor Qwen3.5-9B, the same model as ours. The proposer is a LoRA on the same model, trained per task (RLOO).
- **Budget.** 20 rounds x 32 harnesses.
- **Numbers.** CP26 2.636 vs OpenEvolve-9B 1.173.
- **Reuse.** Same executor as ours, but per-problem search with no train/test split, so the protocol does not match.

### 2.12 Harness-R1 (2608.02276, Shao et al., v1 2026-08-03)
- **Splits.** WebShop test 500, ALFWorld test 500 (109 new_std + 391 sampled from train_valid, so not the standard 134 unseen), DBBench 300.
- **Models.** Executor frozen Qwen3.5-9B; the 9B engineer is trained (SFT + GRPO).
- **Numbers.** Average 44.3 to 53.6.
  - Qwen3.5-9B: WebShop 31.2 to 42.2, ALFWorld 40.6 to 53.2, DBBench 61.0 to 65.3.
  - Qwen3-8B: 30.6 to 34.6, 23.0 to 27.7, 49.3 to 57.3.
- **Reuse.** Code and weights are public. But the ALFWorld split is non-standard; do not compare it with 134-unseen numbers.

### 2.13 EvoHarness-RL (2608.05446, Ning et al., v2 2026-10-05)
- **Benchmarks.** ALFWorld (SkillRL splits; seen 140), WebShop, WebArena (50 eval).
- **Models.** Qwen3-8B with SFT + GRPO, i.e. weights trained.
- **Numbers.** ReAct 47.8 / 12.0 / 14.0; ACE 51.4 / 3.2 / 16.0; SkillRL 85.0 / 73.2 / 18.0; EvoHarness-RL 95.0 / 80.6 / 26.0.
- **Trap.** Some rows are copied from SkillOS. Its Qwen3-8B ReAct on ALFWorld is 47.8, while MetaDecomp's Qwen3-8B ReAct on 134-unseen is 79.6: same model and benchmark, a 32-point gap from prompt and step-limit differences.

### 2.14 ACE (2510.04618, Zhang et al., ICLR 2026)
- **Benchmarks.** AppWorld (test-normal and test-challenge; TGC/SGC), FiNER, Formula, DDXPlus, BIRD.
- **Models.** DeepSeek-V3.1 non-thinking for all three roles.
- **Numbers.**
  - AppWorld average: ReAct 42.4, GEPA 46.4, DC 51.9 (online), ACE 59.4 (offline).
  - Finance: base 69.1, GEPA 72.5, ACE 81.9.
- **Cost.** Reported: AppWorld offline 9,517 s and 357 rollouts vs GEPA 53,898 s.
- **Reuse.**
  - AppWorld splits are official and public, and the code is public.
  - GEPA, MIPROv2, DC and ICL all have numbers on the same executor.
  - The executor is 671B, so a 9B executor would need fresh baselines.

### 2.15 SkillX (2604.04804) and SkillPyramid (2606.03692)
- **SkillX.**
  - Splits: BFCL multi-turn base 50 train / 150 test (random); AppWorld test-normal; tau2 official splits.
  - Metric: Avg@4 / Pass@4.
  - Executors: Qwen3-32B, Kimi-K2, GLM-4.6. Baselines: A-Mem, AWM, ExpeL. Held-out instances only.
- **SkillPyramid.**
  - Splits: ALFWorld eval_out_of_distribution (134), ScienceWorld test_indices (211), WebShop 200.
  - Executors: DeepSeek-V3.2, GPT-4.1, Gemini 2.5 Pro, Qwen3-235B. 7B RoboEgo on ALFWorld unseen: 27.6 to 29.9.
  - Baselines: ReAct, Reflexion, ExpeL, SkillNet, SkillX.
- Both report held-out instances only. Both have public code; the seed libraries are not released.

### 2.16 SkillOpt (2605.23904, Yang et al., v2 2026-05-25)
- **Benchmarks.** Six: SearchQA, SpreadsheetBench, OfficeQA, DocVQA, LiveMath, ALFWorld (39 train / 140 selection / 134 test). Other splits use split_seed 42; the ratio is inconsistent (2:1:7 vs 4:1:5).
- **Models.** Optimizer GPT-5.5.
- **Numbers (Qwen3.5-4B, no skill to SkillOpt).** SearchQA 68.1 to 71.2, Spreadsheet 9.3 to 23.9, OfficeQA 14.5 to 29.7, DocVQA 86.9 to 89.0, LiveMath 22.4 to 52.0, ALFWorld 30.6 to 81.3. GEPA and Trace2Skill rows exist on the same executor.
- **Runs.** Single runs.
- **Cost.** Training tokens 20.8M-213.8M per benchmark.
- **Code.** aka.ms/SkillOpt.

### 2.17 MetaDecomp (2611.33822, 2026-11-25)
- **Benchmarks.** ALFWorld official 134 unseen. ScienceWorld 211 test tasks (the same count as SkillPyramid's subset).
- **Models.** Actors Qwen3-4B, Qwen3-8B, Qwen3.5-9B (ScienceWorld only), Qwen3.5-27B. Outer loop GLM-5.3-Flash.
- **Runs.** 3 evaluation runs, mean +/- sd.
- **ALFWorld (Table 1).**
  - Qwen3-8B: ReAct 79.6, MPO 90.3, SkillOpt 85.6, MetaDecomp 94.5.
  - Qwen3-4B: ReAct 69.4, SkillOpt 70.4, MetaDecomp 86.3.
- **ScienceWorld Qwen3.5-9B (Table 2).** ReAct 56.5, MPO 55.8, AutoRefine 55.2, SkillOpt 66.8, MetaDecomp 69.5.
- **Transfer.** Cross-type transfer is mixed. On the 8-benchmark fusion panel, memory adds only +0.63 pp.
- **Reuse.** This is the only published table with a Qwen3.5-9B executor and four baselines on a standard split. Code comes on acceptance.

### 2.18 AFlow-lineage workflow papers: AdaptFlow (2508.08053), FlowBank (2606.11290), MAS-Zero (2505.14996)
- **AdaptFlow.**
  - Splits: AFlow's 1:4 validation:test splits (HotpotQA 200/800, DROP 200/800, HumanEval 33/131, MBPP 86/341, GSM8K 264/1055, MATH-L5 119/486), plus AIME 91/373 and OlympiadBench 51/212.
  - Executor GPT-4o-mini-0718, optimizer GPT-4.1, temperature 0.5.
  - **Its ADAS and AFlow rows equal the numbers in the AFlow paper.** For example, AFlow MATH 56.2 and ADAS MBPP 53.4 are cited, not re-run. This sub-field already compares with cited numbers.
  - "Unseen tasks" means re-clustered test instances of the same benchmarks.
- **FlowBank.** Same split sizes on MATH, MBPP and DROP; executor GPT-4o-mini. Compares 13 baselines including ADAS, AFlow, MaAS and ScoreFlow.
- **MAS-Zero.** Different benchmarks. Reports that meta-agents of 20B or smaller (Qwen2.5-7B, GPT-OSS-20B) cannot reliably write valid Python.

### 2.19 Meta-Agent Challenge (2606.04455, 2026-06-03)
- **Setup.** A coding meta-agent gets a sandbox and a dev-set evaluation API for 12 h (reasoning domains) or 24 h (agentic). Its artifact is scored once on test.
- **Domains.**
  - AIME: dev 2022-23 (60), test 2024-25 (60).
  - Science: dev HLE multiple-choice (591), test GPQA-Diamond (198).
  - LiveCodeBench: 732 / 323.
  - SWE-V: 250 / 250.
  - Terminal-Bench: dev TB-Pro, test TB2.0.
- **Executor.** Qwen3-8B on vLLM for the reasoning domains; Haiku 4.5 for the agentic ones.
- **Runs.** 3 runs per configuration, reported as mean +/- sd.
- **Numbers (Qwen3-8B).** Human scaffold vs best meta-agent: AIME 0.733 vs Sonnet 4.6 0.783; GPQA 0.597 vs Opus 4.6 0.572; LCB 0.555 vs Opus 4.6 0.557.
- **Reuse.** Code is public. 39 meta-agent configurations, including Claude Code with Opus 4.6/4.7, are reported on one fixed small-executor setting.

### 2.20 Others (brief)
- **MemoHarness (2607.14159).** TB 80/20 split with seed 42, giving 18 test tasks; GPT-5.3-Codex. MH was not run because there was no usable implementation.
- **StarHarness (2608.24804).** Enterprise benchmarks with search/selection/holdout splits; GPT-5.4.
- **Agent Optimizers Compound (2607.14004).** TB2.0 hard tier; GEPA 66.0 vs MH 64.6 LifelongAvg; GPT-5.5.
- **Harmony Harness (2610.15150).** Secure code. HO crash-type families and cross-benchmark zero-shot transfer: HH 57.1 vs MH 39.3.
- **HarnessFlow (2611.06254).** Six benchmarks, seed-42 val/test splits, GPT-5.4-mini, 5 runs. MH 65.53 vs HarnessFlow 69.48.
- **GRASP (2605.29668).**
  - MedAgentBench OOD = held-out task types 6 and 7.
  - Cross-benchmark library transfer is mostly neutral or negative.
  - When the baselines get the same acceptance gate, they improve in-domain but none improves OOD.
- **AFTER (2606.23127).**
  - Unseen tasks per role, with cross-role transfer at -4.8 to -7.5.
  - EvoSkill: +14.9 on train but -2.7 on test.
  - Executors include Qwen3.5-9B (15.7 to 18.7 with static skills).
- **BenchTrace (2605.29225).** Type-3 (cross-subtask) evolution methods fall below ReAct on Jericho.
- **ReGAL (2401.16467).** CodeLlama-7B numbers; held-out instances plus unseen TextCraft objects.

---

## 3. Which benchmarks recur, and which protocol is standard

### Recurring benchmarks (count of papers in this survey)
- **Terminal-Bench 2.0/2.1**: 9 papers. Meta-Harness, STITCH, ModularRSI, Multi-task, Evo-Harness, MemoHarness, Agent-Optimizers, Rethinking, MAC.
  - Every one uses a different subset or split (89 / 45 / 44 / 34 / 29x3 / 22 / 18) and a different frontier executor. There is no shared setting.
- **ALFWorld**: 9. SkillPyramid, SkillOpt, MetaDecomp, EvoHarness-RL, Harness-R1, GRASP, BenchTrace, plus SkillRL and MPO as cited sources.
  - The official 134-unseen split is shared by SkillPyramid, SkillOpt and MetaDecomp. Harness-R1 and GRASP use other splits.
- **SWE-bench Verified**: 6. STITCH, ModularRSI, Multi-task OOD, HarnessFlow, MAC, Rethinking (TB only).
- **WebShop**: 6. SkillPyramid, Harness-R1, EvoHarness-RL, HarnessFlow, GRASP, BenchTrace.
- **AppWorld**: 3. ACE, SkillX, HarnessFlow.
- **HotpotQA family**: 4. HL-TTA (to MuSiQue/2Wiki), HarnessForge (SearchQA), AdaptFlow, and AFlow itself.
- **ScienceWorld**: 3 (SkillPyramid, MetaDecomp, BenchTrace).
- **Reasoning Gym**: 2 (HL-TTA, MemoHarness transfer).
- **AutomationBench**: 3 (OO-Harness, StarHarness, MetaExp).
- **AFlow math/code/QA sets**: AFlow, ADAS, MaAS, ScoreFlow, AdaptFlow, FlowBank, MAS-Zero.

### Protocol facts
1. **Most papers test only on held-out instances of the benchmarks they searched on.**
   - About 20 of 31 papers do this. Examples: Meta-Skills, SkillX, SkillPyramid, ACE, HarnessFlow, OO-Harness main table, STITCH main table, AdaptFlow, FlowBank, SkillOpt.
   - Several call held-out instances "unseen tasks". Examples: AdaptFlow; SkillPyramid's "unseen" = ALFWorld out-of-distribution rooms.
2. **Held-out task families or benchmarks appear in only a few papers.**
   - HL-TTA: Reasoning Gym families, and HotpotQA to MuSiQue/2Wiki.
   - Multi-task Self-Evolving: 5 benchmarks held out.
   - ModularRSI: benchmark-disjoint evolution data, 2x2 matrix.
   - Harmony Harness: unseen crash-type families, cross-benchmark.
   - GRASP: held-out task types, cross-benchmark.
   - MAC: different dev and test benchmarks in 2 domains.
   - MetaExp: held-out benchmarks, but it trains weights.
   - HarnessForge: TMDB and API-Bank, but it trains a LoRA.
   - OO-Harness: one held-out-app OOD test.
   - Meta-Harness: 9 held-out classification datasets.
3. **The protocol requested by the critique paper is train / validation / test with disjoint tasks.** Rethinking (2607.12227) asks for this, plus pass@1 as primary metric, and plus parallel-sampling and sequential-refinement baselines at a matched rollout budget. StarHarness and SkillOpt follow it explicitly.
   - Under that protocol on TB2.1, harness evolution gave 0.0 to +1.2 over the initial harness.
4. **Where held-out transfer is reported, it is often near zero or negative:**
   - OO-Harness OOD: falls back to base; MH loses 14 points.
   - AFTER cross-role: -4.8 to -7.5.
   - GRASP: transfers into FHIR-AB are negative.
   - BenchTrace Type 3: below ReAct.
   - MetaDecomp fusion panel: +0.63.
   - Meta-Skills cross-model: all CIs include 0.
5. **Small executors (10B or fewer) are rare and mostly paired with weight training.**
   - Weight training: HL-TTA, HarnessForge, Harness-R1, EvoHarness-RL, HarnessTTT.
   - Frozen-everything methods with small-executor tables: SkillOpt (Qwen3.5-4B), MetaDecomp (Qwen3-4B/8B, Qwen3.5-9B), MAC (Qwen3-8B), AFTER (Qwen3.5-9B, Gemma-4 E4B), ReGAL (CodeLlama-7B).
6. **Runs.** Many papers use single runs: Meta-Skills, SkillOpt, StarHarness, MemoHarness, AdaptFlow. Those with 3 runs: OO-Harness, Harness², MetaDecomp, MAC, ModularRSI (3 rollouts), Multi-task (3 runs, one config). HarnessFlow uses 5.

---

## 4. Citing published baseline numbers instead of re-running: ranked settings

Criteria: how many baselines have published numbers on one identical setting (benchmark version, split, executor, metric), whether split IDs are public, whether the executor is open and 10B or smaller, and whether the setting supports a held-out-family claim.

**Rank 1. ALFWorld official 134-unseen + ScienceWorld 211 test, Qwen3-8B or Qwen3.5-9B executor (MetaDecomp tables).**
- **Published rows on one setting.**
  - ALFWorld/Qwen3-8B: ReAct, AdaPlanner, MPO, AutoRefine, SkillOpt, MetaDecomp. Six rows, each 3 runs with SD.
  - ScienceWorld/Qwen3.5-9B: the same six rows. This is our exact executor.
- **Splits.** The splits are official and public. ALFWorld's eval_out_of_distribution is also what SkillPyramid and SkillOpt use.
- **What we would adopt.** Their step limits and prompt format, and Qwen3.5-9B for ScienceWorld. ALFWorld has no Qwen3.5-9B row; only Qwen3-4B and Qwen3-8B.
- **Weakness.** Held-out instances only, unless we treat ALFWorld and ScienceWorld as held-out families for our meta-test, which is legitimate in our design. MetaDecomp's own cross-type table gives a reference point.
- **Traps.**
  - The ReAct baseline is very sensitive to the agent template: Qwen3-8B ReAct is 79.6 in MetaDecomp vs 47.8 in EvoHarness-RL.
  - Some SkillOpt rows are MetaDecomp re-runs with GLM-5.3-Flash as the distiller (marked with a dagger), not SkillOpt's own numbers. SkillOpt's own Qwen3.5-4B ALFWorld 81.3 used a GPT-5.5 optimizer.
  - MetaDecomp code is not yet released.
  - ScienceWorld "211 test tasks" must be checked to be the same subset as SkillPyramid's test_indices.json.

**Rank 2. The AFlow split family (HotpotQA, DROP, HumanEval, MBPP, GSM8K, MATH-L5 at 1:4 val:test), GPT-4o-mini executor.**
- **Published rows on one setting.** Vanilla, CoT, Reflexion, Debate, Self-Refine, ADAS, AFlow, MaAS, ScoreFlow, AdaptFlow, FlowBank. About 10-13 baselines, all on identical splits and executor.
- **Precedent.** The citing practice is already established: AdaptFlow copies AFlow's ADAS/AFlow rows.
- **Splits.** Public in the AFlow/MetaGPT release (should be verified file by file before use).
- **What we would adopt.** GPT-4o-mini (closed; parameter count not public; cheap) as executor for that table only. No 9B numbers exist.
- **Weakness.** These are single-turn workflow tasks, not interactive. AdaptFlow's "unseen" claim is within-benchmark.
- **Traps.**
  - GPT-4o-mini-0718 snapshot availability.
  - Temperature: AdaptFlow uses 0.5.
  - Executor drift can explain a few points.
  - AFlow numbers are themselves averages over 3 runs.

**Rank 3. Meta-Agent Challenge reasoning domains (AIME 22-23 to 24-25, HLE to GPQA-D, LiveCodeBench split), Qwen3-8B executor.**
- **Published rows on one setting.** A human scaffold plus 39 meta-agent configurations (including Claude Code with Opus 4.6/4.7 and Sonnet 4.6, Codex, Gemini-CLI, open models), 3 runs each, on a fixed open Qwen3-8B executor.
- **Splits.** Dev and test are different benchmarks for Science, and different years for AIME. This is the closest published analogue of "outer agent builds a harness, scored once on held-out data with a small frozen executor".
- **Code.** Public.
- **Weakness.** These are not harness-learning methods (no MH, ACE or GEPA rows). Budgets are 12 h wall-clock, not iterations.
- **Trap.** Executor is Qwen3-8B, not Qwen3.5-9B. Using Qwen3.5-9B would break comparability.

**Rank 4. Reasoning Gym held-out families + HotpotQA to MuSiQue/2Wiki (HL-TTA), Qwen3-8B solver.**
- **Why it ranks.** The best protocol match (held-out families, held-out benchmarks, small frozen solver, 5-round adaptation).
- **Why it ranks lower.**
  - Only HL-TTA's own rows exist (seed, base proposer, RL proposer, teacher).
  - Instance seeds and code are not stated.
  - Its proposer is RL-trained.
- **Use.** Mainly to claim protocol comparability, not baseline coverage. Reasoning Gym is procedurally generated, so families and seeds can be fixed and released by us.

**Rank 5. AppWorld test-normal / test-challenge (ACE), DeepSeek-V3.1 executor.**
- **Published rows on one setting.** ReAct, ICL, MIPROv2, GEPA, DC, ACE on identical official splits and executor.
- **Leaderboard.** The ACE leaderboard exists.
- **What we would adopt.** DeepSeek-V3.1 (671B, open weights but not small) to cite these numbers.

**Not recommended for cited-number comparison: Terminal-Bench 2.x.**
- It recurs the most, but no two papers share split, executor and harness base.
- MH numbers there are mostly re-implementations.
- Rethinking shows harness evolution adds roughly nothing on a held-out TB2.1 split.

### Traps a reviewer is likely to raise for cited-number comparisons
1. **Different executor snapshot or quantisation.** For example, Qwen3-8B with thinking on vs off, a vLLM version, or a GPT-4o-mini date. Must match exactly and be stated.
2. **Different agent template, step limits and parser.** The ALFWorld ReAct gap of 79.6 vs 47.8 for the same model shows the scale of this effect.
3. **Ported baselines.** Many "Meta-Harness" or "GEPA" numbers in the literature are reduced re-implementations: AAH ports, Harness² offline MH, HarnessFlow. Cite the paper that produced the number and describe the port.
4. **Unreleased subsample IDs.** STITCH 100/45, MH classification splits, HL-TTA Reasoning Gym draws, SkillOpt ratios. Numbers on unreproducible subsets cannot be matched.
5. **Budget mismatch.** Our Opus proposer cost vs their proposer (GPT-4.1, GLM-5.3-Flash, GPT-5.5) and rollouts. Report proposer tokens and dollar cost; Rethinking asks for matched rollout budgets and simple test-time-scaling baselines (parallel sampling, sequential refinement), which no cited table provides. We would have to run those two cheap baselines ourselves.
6. **Weight-trained vs frozen.** Many small-executor rows come from methods that train LoRA or RL (HarnessForge, Harness-R1, EvoHarness-RL, HL-TTA proposer). Label them as such.
7. **Held-out instances vs held-out families.** Cited baselines were tuned on the same benchmark's training instances, while ours would be meta-tested on unseen families. The comparison favours them, which is acceptable if stated. But the reverse (we tune on target instances) would not be.
8. **Single-run baselines.** Many cited numbers have no variance (SkillOpt, AdaptFlow, StarHarness). We report mean +/- SD over at least 3 runs and note the asymmetry.
9. **Evaluator or verifier access during search.** Rethinking criticism 2: searching with the test benchmark's unit tests. MAC found label exfiltration by GPT-5.3-codex. State what feedback our inner loop sees.
