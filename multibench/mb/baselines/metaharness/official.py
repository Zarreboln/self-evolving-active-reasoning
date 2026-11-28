"""The official Meta-Harness texts, read from the pinned clone at run time, with the TB2-only parts adapted.

Every substitution is listed in SUBS with its reason; each must match the official text exactly once, so a change in
the clone fails loudly instead of silently changing the prompt.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

CLONE = Path(__file__).resolve().parents[4] / "meta_harness_official"
COMMIT = "8123cca"
TB2 = CLONE / "reference_examples" / "terminal_bench_2"
SKILL = TB2 / ".claude" / "skills" / "meta-harness-terminal-bench-2" / "SKILL.md"
SKILL_NAME = "meta-harness"
MODEL = "Qwen3.5-9B"

# proposer settings of meta_harness.py propose_claude()
EFFORT = "max"
TIMEOUT = 2400
# Claude Code now runs Agent subagents in the background by default; in -p mode the session then ends while the
# analysis subagent is still working and kills it (seen 2026-11-28, mhoff_pb_sciworld iter001). The official
# workflow expects each subagent to return its result to the main session (Step 1 -> Step 2), as the CLI did
# when the reference example was written, so subagents run in the foreground.
ENV = {"CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1"}


def check_clone():
    head = subprocess.run(["git", "-C", str(CLONE), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    if not head.startswith(COMMIT[:7]):
        raise RuntimeError(f"{CLONE} is at {head!r}, expected the pinned {COMMIT}")
    if subprocess.run(["git", "-C", str(CLONE), "status", "--porcelain"], capture_output=True, text=True).stdout:
        raise RuntimeError(f"{CLONE} has local changes")


OUR_CONTEXT = """## CONTEXT

You are evolving the **harness** of an agent that plays text games. It is located in `agents/baseline.py`.

**The search space is arbitrary Python code** within the sandbox rules in `INTERFACE.md`: you can change the prompts,
how observations and history are shown to the model, the control flow, add extra model calls, and add code that tracks
state or helps decide -- anything expressible in the allowed Python is fair game. The only constraint is that the file
defines `run_episode(env, chat)` in the same way as `agents/baseline.py` does (for compatibility with the eval
harness).

**Model: {model}** (frozen, thinking mode off). Evaluation uses {n_tasks} task(s) x {n} problems each, one episode
per problem; a candidate's score is the mean over tasks of its mean episode score in [0, 1].

**Key files to read:**

- `agents/baseline.py` - the full baseline implementation.
- `INTERFACE.md` - what `env` and `chat` provide, and what the harness may import and call.

You should copy over one of the agents in `agents/` as a starting point. **You can rewrite any part of it.** Never
import from other candidate agents. Copy any code you want to reuse.

## CANDIDATE DESIGN

Each candidate is a **single Python file** at `agents/<name>.py` that defines `run_episode(env, chat)`. No
subdirectories needed.

### What you can and cannot modify

- **CAN**: edit your new `agents/<name>.py` file freely.
- **CANNOT**: modify any existing agent file, `check_harness.py`, `mock_env.py` or `harness_lib.py`.

"""

OUR_NOTES = """## IMPORTANT NOTES

- `run_episode(env, chat)` is called once per episode and should return when `env.done` is true.
- `INTERFACE.md` lists what the harness may import and call; `check_harness.py` enforces it.
"""


def _between(text, start, end):
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


def skill(n_tasks, n):
    """The proposer skill: the official TB2 SKILL.md with the TB2-only parts adapted (see SUBS)."""
    check_clone()
    s = SKILL.read_text()
    tb2_context = _between(s, "## CONTEXT", "### Design principles")
    tb2_notes = s[s.index("## IMPORTANT NOTES"):]
    subs = [
        ("name: meta-harness-terminal-bench-2", f"name: {SKILL_NAME}", "skill name"),
        ("description: Run one iteration of AgentHarness evolution for Terminal-Bench 2.",
         "description: Run one iteration of harness evolution for text games.", "domain"),
        ("# Meta-Harness (Terminal-Bench 2)", "# Meta-Harness (text games)", "domain"),
        (tb2_context, OUR_CONTEXT.format(model=MODEL, n_tasks=n_tasks, n=n),
         "TB2 scaffold (Terminus2 subclass, harbor, its methods) -> our run_episode interface"),
        ("- Your primary goal is to improve the agent's performance (pass rate) on the full 89-task "
         "Terminal-Bench-2 dataset.",
         "- Your primary goal is to improve the agent's performance (mean score) on the evaluation tasks.", "metric"),
        ("1. Copy over one of the agents in `agents/` as a starting point: `agents/<snake_case_name>.py`. Your final "
         "agent should be a subclass of `harbor.agents.terminus_2.terminus_2.Terminus2`.",
         "1. Copy over one of the agents in `agents/` as a starting point: `agents/<snake_case_name>.py`. Your final "
         "agent must define `run_episode(env, chat)`.", "interface"),
        ("3. **Smoke test**: validate import (`uv run python -c \"from agents.<name> import *; print('OK')\"`)",
         "3. **Smoke test**: `python check_harness.py agents/<name>.py` and `python mock_env.py agents/<name>.py`",
         "smoke-test command"),
        ('      "import_path": "agents.<name>:AgentHarness",', '      "path": "agents/<name>.py",',
         "candidate locator"),
        ("The prompt must include the candidate name, class name, specific changes",
         "The prompt must include the candidate name, specific changes", "no class name"),
        (tb2_notes, OUR_NOTES, "TB2 implementation notes -> ours"),
    ]
    for old, new, why in subs:
        if s.count(old) != 1:
            raise RuntimeError(f"official SKILL.md changed: {why!r} matched {s.count(old)} times")
        s = s.replace(old, new)
    return s


SUBS_DOC = "see skill(): each (official, ours, reason) triple"


def system_prompt(n_tasks, n):
    """As claude_wrapper.run() injects skills: prefix + '## Skill: <name>' + the skill file."""
    return f"Follow these skill instructions:\n\n## Skill: {SKILL_NAME}\n{skill(n_tasks, n)}\n\n"


def task_prompt(iteration, n_tasks, n):
    """meta_harness.py render_task_prompt(), with the dataset line adapted and paths relative to the workspace."""
    return (
        f"Run iteration {iteration} of the harness evolution loop. "
        f"Model: {MODEL}. "
        f"Start from agents/baseline.py as the parent.\n\n"
        f"## Eval split: {n_tasks} task(s) x {n} problems\n\n"
        f"Focus on harness changes that help the agent solve these games.\n\n"
        f"## Run directories\n"
        f"All logs and results for this run are under `logs/` and `jobs/`.\n"
        f"- `logs/evolution_summary.jsonl` — past results\n"
        f"- `logs/frontier_val.json` — frontier\n"
        f"- `jobs/<agent>/` — each evaluated agent's scores and episode traces\n"
        f"- Write pending_eval.json to: `logs/pending_eval.json`"
    )
