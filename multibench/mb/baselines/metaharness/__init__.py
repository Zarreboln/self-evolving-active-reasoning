"""Meta-Harness baseline with its official code and prompts (user, 2026-11-28).

Official code: github.com/stanford-iris-lab/meta-harness, cloned at ar_harness/meta_harness_official, pinned to
8123cca (2026-10-01), MIT license. We follow its Terminal-Bench 2 reference example, the one that evolves an agent
scaffold (reference_examples/terminal_bench_2): its loop (meta_harness.py), its proposer skill (SKILL.md) and its
task prompt (render_task_prompt), with the proposer settings of propose_claude().

What is the official one, and what is ours:

  official, unchanged          | the loop: baseline eval -> per iteration: propose -> validate + smoke -> benchmark
                               |   -> update frontier_val.json and evolution_summary.jsonl (meta_harness.py)
                               | the skill text: CRITICAL CONSTRAINTS, anti-overfitting rules, design principles,
                               |   the three-step WORKFLOW (analysis subagent, implementation subagent,
                               |   pending_eval.json), read from the clone at run time (official.py)
                               | the proposer: Claude Code, Opus, effort "max", tools Read/Glob/Grep/Agent/Write/
                               |   Edit/Bash, the skill appended to the system prompt
                               | one candidate per iteration (the TB2 skill: "You MUST produce 1 new agent variant")
  adapted (official.py, SUBS)  | the TB2-only parts of the skill: what the agent file is (a Terminus2 subclass ->
                               |   a file defining run_episode(env, chat)), its key methods, the smoke-test command,
                               |   the import path in pending_eval.json; the dataset line of the task prompt
  experiment B (same for every | search 20 problems per task, 5 iterations; final: top 3 by search -> selection 20
  method)                      |   -> best -> test, one episode per problem (mb.evolve.orchestrate.final)
  sandbox                      | the proposer runs in our Docker sandbox (workspace only, Anthropic API only)

    python -m mb.baselines.metaharness.driver --run mhoff_global --cells a,b,... --seed textarena_standard
    python -m mb.baselines.metaharness.driver --run mhoff_global --cells ... --final --test-cells x,y
"""
