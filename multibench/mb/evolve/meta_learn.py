"""Meta-learning the harness library (user, 2026-11-28; plan: notes/meta_learning_plan.md, fast version).

theta = the state the code model adapts a new task with:
  graph.json             the code library: skeletons and modules; each node's `desc` is its card (what it does,
                         when it applies, when it does not)
  compose_playbook.md    how to use the library when composing a new task's first harness
  edit_playbook.md       how to edit a harness online, between groups of problems
The fixed protocol (interface, files, rules) is deploy3's / soft_tree3's prompts, unchanged; the playbooks are
appended to them. Opus and Qwen are frozen.

Inner loop (one development task, as if new): the task's own memberships are removed from the library; probe 3
search problems with the base agent, describe, compose from theta, then play the remaining 17 search problems in
GROUPS groups with one edit before each later group (deploy3 version B --simple), every prompt carrying theta's
playbooks.
Outer loop: one code-model session reads every inner run of the round (group scores, harness versions, edit
proposals, traces, what was composed from which nodes) and edits theta: node code, node cards, both playbooks.
Meta-test: deploy3 version B --simple on the test tasks with the final theta (run dep3_M), compared with dep3_B
(the same procedure with the distilled library and no playbooks).

    python -m mb.evolve.meta_learn --run meta1 --rounds 2           # meta-train
    python -m mb.evolve.meta_learn --run meta1 --test               # meta-test with the last theta
"""
from __future__ import annotations

import argparse
import re
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mb.evolve import deploy3 as D
from mb.evolve import remote
from mb.evolve import soft_tree3 as S
from mb.evolve.check import problems

RUNS = Path.home() / "evo_b_runs"
SEED_GRAPH = RUNS / "ours3_mh" / "state" / "v020"
DEV_SEARCH = Path.home() / "expb_inputs" / "dev_search.json"      # first 20 search problems per development task
GROUPS = 3

PLAYBOOK_START = {"compose_playbook.md": "(empty: no guidance yet beyond the task above)\n",
                  "edit_playbook.md": "(empty: no guidance yet beyond the task above)\n"}
THETA_DOCS = list(PLAYBOOK_START) + ["structure_tree.md"]

OUTER_TASK = """# Improve the library that new tasks start from

A frozen code model (you, in other sessions) adapts a harness to each new game: it composes a first harness from a
shared library, then edits it before each later group of problems. A frozen open model plays through the harness.
`theta/` is what those sessions are given:
- `theta/nodes/<id>.py` and `<id>.json`: the shared code. `kind` is skeleton (`workflow`) or module; `members`,
  `slots`, `parents`, `role` as used. `desc` is the node's **card**. Who reads it: the compose session, next to the
  node's code, when it decides whether and how to use this node. Scope: this one node.
- `theta/compose_playbook.md`. Who reads it: the compose session, once, at the start of a new game. What that session
  has: the game's instructions, three traces of a plain agent on it, a short description and structure of the game,
  and the whole library with the structure tree. What it decides: the first harness for the game. Scope:
  how to go from those materials to a first harness.
- `theta/structure_tree.md`. Who reads it: the compose session, with the library. Scope: how earlier games are
  grouped by what they are, and which components each group uses, so a new game can be placed and matched.
- `theta/edit_playbook.md`. Who reads it: each online-edit session, before a group of problems. What that session
  has: the harness in use, its earlier versions with their proposals, and the traces of every problem played so far
  (no scores). What it decides: the version played on the next group. Scope: how to go from those traces to the
  next version.

`rounds/` holds this round's runs, one folder per development game treated as new (its own code was hidden from the
library): `this_game.txt`, `compose.json` (which nodes were used and why), `versions/<v>/harness.py` and
`proposal.md` for the composed harness `v0` and each edit, `episodes/<group>/<episode>/trace.md`, and `scores.json`:
the mean score of each group, in play order (group 1 was played by `v0`, each later group by the version edited
just before it). The aim is the mean over groups and games, i.e. a good start and fast improvement.

You may change anything in `theta/`: node code (edit, delete, add), node cards, the structure tree and both playbooks, so that the
next new games adapt better. Write `changes.md`: each change and the evidence for it (game folder, group, episode).

Rules: no game or benchmark names, no answers or instance-specific content anywhere in `theta/`; general knowledge is
fine. Node code must stay a standalone Python file under the harness rules (`python check_harness.py <file>` must
pass for every node you touch). Keep cards and playbooks short: they are read at the start of every session.
"""


# ---------------- neutral prompts (user, 2026-11-28: no strong leaning; the playbooks start empty) ----------------
NEUTRAL_DESCRIBE = """# Describe a new game

`evidence/{tid}/` has a few traces of a plain agent playing a game (its instructions are the first message).
Write `description.txt`: one or two sentences on what the game is: what the agent has to achieve, what it observes,
and what feedback it gets. Describe the game, not how to play it. No game or benchmark names.
Write `capabilities.json`: an empty list `[]`.
"""


def neutral_compose(t):
    subs = [("`this_game.txt` gives its description and required capabilities", "`this_game.txt` describes it"),
            (" how many games use them (more = more general)", " how many games use them"),
            ("Write `harness.py` for game `{tid}` by putting together what fits from these, adapting only what this game needs\n"
             "to run: its formats, symbols, lengths, wording of its messages. Do not add new strategies or tune it to the\n"
             "traces; improving it is the next step. If nothing fits, keep the base agent. Write `harness.md`:",
             "Write `harness.py` for game `{tid}`; you may use any of these, adapt them, or write your own. Write `harness.md`:")]
    for a, b in subs:
        assert a in t, a[:50]
        t = t.replace(a, b)
    return t


def neutral_edit(t):
    a = ("there are no scores: only what the game\nitself says in the traces (its messages, and whether it says an episode was won or lost) tells you how an\n"
         "episode went.")
    assert a in t
    t = t.replace(a, "you are not given scores; the traces show\neverything the game said.")
    i, j = t.index("## How to read the evidence"), t.index("## Rules")
    t = t[:i] + ("## What to do\n\nImprove the harness for the next problems, using the evidence. Before you finish, check that it\n"
                 "passes `python check_harness.py harness/harness.py` and runs with `python mock_env.py`. Write `proposal.md` in\n"
                 "the workspace root: what you changed and why.\n\n") + t[j:]
    return t


def neutral_edit_note(t):
    for a, b in [("- Keep functions small and named for what they do, with symbols, lengths and formats as named parameters. No game\n"
                  "  or benchmark names anywhere.", "- No game or benchmark names anywhere."),
                 ("- The next problems are split between the version in use and yours; a judge reads both sides' traces and keeps\n"
                  "  the one that plays better.", "- Your version is used for the next problems.")]:
        assert a in t, a[:40]
        t = t.replace(a, b)
    return t


# ---------------- no numeric retrieval: the whole library, a learnable structure tree (user, 2026-11-28) ----------------
COMPOSE_ML = """# Build a new game's first harness

A frozen open model plays games through harnesses (`run_episode(env, chat)`; `base_agent.py` is the plain starting
agent). Game `{tid}` is new: `this_game.txt` describes it and gives its structure, and `evidence/{tid}/` has a few
traces of the base agent on it. You are given the library learned on earlier games:
- `nodes/`: code components (`<id>.py`), each with `<id>.json`: its kind (`workflow` = skeleton, or module), its card
  (`desc`), the earlier games that use it, and for skeletons their slots.
- `similar_games/`: the earlier games' complete harnesses (`taskN.py`, described in `taskN.md`; `about.json` gives
  each one's structure and which components it uses).
- `structure_tree.md`: how the earlier games are grouped by structure, and which components each group uses.

Write `harness.py` for game `{tid}`; you may use any of this, adapt it, or write your own. Write `harness.md`: how the
harness works, its main functions and what each does, its parameters. Write `compose.json`:
{{"used_nodes": ["<node id>", ...], "used_games": ["taskN", ...], "notes": "<what you took from where>"}}.
No game or benchmark names or answers anywhere. `check_harness.py` checks the static rules; `replay_test.py`
replays this game's recorded episodes to it (`python replay_test.py harness.py`): it must pass.
"""


def tid_of(x):
    return f"task{D.DEV_CELLS.index(x) + 1}"


def initial_structure_tree(g):
    """theta r0's structure tree, from the earlier games' structure profiles and configs: goal, then the feedback or
    observation channel; each leaf lists its games and the components they use."""
    top = lambda d: max(d.items(), key=lambda kv: kv[1])[0] if d else "?"
    groups = {}
    for x in g["order"]:
        st = g["structures"].get(x, {})
        groups.setdefault(top(st.get("goal", {})), {}).setdefault(top(st.get("observation_channel", {})), []).append(x)
    lines = ["# Structure tree", "", "Earlier games grouped by what they are; each group lists the components its games use.", ""]
    for goal, chans in groups.items():
        lines.append(f"- goal: {goal}")
        for ch, xs in chans.items():
            comps = []
            for x in xs:
                cf = g.get("configs", {}).get(x, {})
                comps += [cf.get("workflow")] + [m for m in (cf.get("slots") or {}).values() if m and m != "own"]
            comps = list(dict.fromkeys(c for c in comps if c))
            lines.append(f"  - observation: {ch}")
            lines.append(f"    - games: {', '.join(tid_of(x) for x in xs)}")
            lines.append(f"    - components: {', '.join(comps) or 'none'}")
    return "\n".join(lines) + "\n"


class NoRetrieval:
    """Mixin for Deploy: hand over the whole library instead of retrieving by structure, plus the structure tree."""
    tree_text = ""

    def start_graph(self):
        g, meta = super().start_graph()
        S.REPR_D = False                       # start_graph turns it on for the v020 graph; keep the neutral text
        return g, meta

    def retrieve(self, g, c):
        self._struct_info, self._by_slot = {}, {}
        tasks = {x: None for x in g["order"] if x in g.get("leaves", {})}
        workflows = {n: None for n, nd in g["nodes"].items() if nd.get("kind") == "workflow"}
        modules = {n: {"role": nd.get("role"), "games_using_it": len(nd.get("members", {}))}
                   for n, nd in g["nodes"].items() if nd.get("kind") != "workflow"}
        return tasks, workflows, modules

    def lay_out(self, d, g, meta, tasks, workflows, modules):
        shown = super().lay_out(d, g, meta, tasks, workflows, modules)
        txt = self.tree_text
        for x in D.DEV_CELLS:                  # leave one out: a hidden game is not in the tree either
            if x not in g["order"]:
                txt = re.sub(rf"\b{tid_of(x)}\b,? ?", "", txt)
        (d / "structure_tree.md").write_text(txt)
        return shown


def load_theta(d):
    g, meta = json.loads((d / "graph.json").read_text()), json.loads((d / "meta.json").read_text())
    books = {k: (d / k).read_text() for k in THETA_DOCS if (d / k).exists()}
    return g, meta, books


def leave_one_out(g, task):
    g = json.loads(json.dumps(g))
    for n in list(g["nodes"]):
        g["nodes"][n].get("members", {}).pop(task, None)
        if not g["nodes"][n].get("members"):
            del g["nodes"][n]
    for nd in g["nodes"].values():
        nd["parents"] = [p for p in nd.get("parents", []) if p in g["nodes"]]
        for sv in (nd.get("slots") or {}).values():
            if sv.get("default") not in g["nodes"]:
                sv["default"] = None
    g["order"] = [x for x in g["order"] if x != task]
    for k in ("leaves", "vecs", "descriptions", "structures", "capabilities", "profiles", "configs", "affinity"):
        if isinstance(g.get(k), dict):
            g[k].pop(task, None)
    return g


def with_playbooks(books):
    """Append the playbooks to the fixed compose and edit prompts (they are str.format templates)."""
    esc = lambda t: t.replace("{", "{{").replace("}", "}}")
    S.TASK_COMPOSE = BASE_COMPOSE + "\n## Playbook: how to use the library (learned)\n\n" + esc(books["compose_playbook.md"])
    NoRetrieval.tree_text = books.get("structure_tree.md", "")
    D.TEST_EDIT = BASE_EDIT + "\n## Playbook: how to edit while playing (learned)\n\n" + esc(books["edit_playbook.md"])


BASE_COMPOSE, BASE_EDIT = COMPOSE_ML, neutral_edit(D.TEST_EDIT)


class Inner(NoRetrieval, D.Deploy):
    """deploy3 version B --simple on development tasks (search problems), leave-one-out library."""

    def __init__(self, a, rdir, g):
        self.a, self.dir = a, rdir
        for d in ("state", "private", "rounds", "exports", "workspaces", "tmp"):
            (self.dir / d).mkdir(parents=True, exist_ok=True)
        self.box = remote.make(a.remote)
        search = json.loads(DEV_SEARCH.read_text())
        self.tasks = [t for t in search if not a.tasks or t in a.tasks.split(",")]
        self.problems = {t: [(t, i) for i in search[t]] for t in self.tasks}
        self.cells = D.DEV_CELLS + [self.cid(t) for t in self.tasks]
        self.units = 0
        self.g0 = g

    @staticmethod
    def cid(task):
        return f"dev:{task}"

    def play(self, tag, code, items):
        """deploy3.play, on the search split (development problems)."""
        dest = self.dir / "exports" / tag / "episodes"
        if self.done(f"{tag}_played"):
            return dest
        hp = self.dir / "tmp" / f"{tag}.py"
        hp.write_text(code)
        cell = items[0][0]
        key = f"{self.a.run}/{self.dir.name}/{tag}/{cell.replace(':', '_')}"
        vis = remote.play(self.box, key, str(hp), cell, "search", [i for _, i in items], visible_only=True)
        dest.mkdir(parents=True, exist_ok=True)
        for tr in sorted(Path(vis).glob("episodes/*/trace.md")):
            (dest / tr.parent.name).mkdir(exist_ok=True)
            shutil.copy(tr, dest / tr.parent.name / "trace.md")
        with (self.dir / "private" / "plays.jsonl").open("a") as f:
            f.write(json.dumps({"tag": tag, "key": key, "cell": cell, "instances": [i for _, i in items]}) + "\n")
        self.record(f"{tag}_played", {"outcome": f"{len(items)} problems"})
        return dest

    def loop(self):
        with ThreadPoolExecutor(len(self.tasks)) as ex:
            fs = [ex.submit(self.run_task, k, t, leave_one_out(self.g0, t), {"scores": {}, "per_episode": {},
                  "last_export": {}, "start": {}, "used": {}, "leaf_cand": {}, "units": 0})
                  for k, t in enumerate(self.tasks, 1) if not self.done(f"T{k}_done")]
            for f in fs:
                f.result()

    def group_scores(self):
        """{task: [mean score per group]} from the private play results (ours, for the outer loop)."""
        self.box.pull()
        out = {}
        for line in (self.dir / "private" / "plays.jsonl").read_text().splitlines():
            p = json.loads(line)
            if "_g" not in p["tag"]:
                continue
            k, rest = p["tag"].split("_g", 1)
            j = int(rest.split("_")[0])
            f = self.box.repo / "play_results" / p["key"] / "private.json"
            if f.exists():
                s = json.loads(f.read_text())
                t = self.tasks[int(k[1:]) - 1]
                out.setdefault(t, {})[j] = s.get("mean_score")
        return {t: [v[j] for j in sorted(v)] for t, v in out.items()}


def outer(a, rdir, theta_in, theta_out, inner):
    """One code-model session that edits theta from the round's inner runs."""
    ws = rdir / "outer_ws"
    shutil.rmtree(ws, ignore_errors=True)
    (ws / "theta" / "nodes").mkdir(parents=True)
    g, meta, books = load_theta(theta_in)
    for n, nd in g["nodes"].items():
        (ws / "theta" / "nodes" / f"{n}.py").write_text(nd["code"])
        info = {k: nd.get(k) for k in ("kind", "desc", "role", "entry", "params", "slots", "parents") if k in nd}
        info["members"] = {f"game{g['order'].index(x) + 1}" if x in g["order"] else "game?": 1
                           for x in nd.get("members", {})}
        (ws / "theta" / "nodes" / f"{n}.json").write_text(json.dumps(info, indent=1))
    for k, v in books.items():
        (ws / "theta" / k).write_text(v)
    shutil.copy(D.HERE / "check.py", ws / "check_harness.py")
    for f in ("harness_lib.py", "mock_env.py"):
        shutil.copy(D.HERE / "ws_template" / f, ws / f)
    scores = inner.group_scores()
    for k, t in enumerate(inner.tasks, 1):
        dst = ws / "rounds" / f"game{k}"
        dst.mkdir(parents=True)
        c = inner.cid(t)
        cw = rdir / "workspaces" / f"T{k}_compose"
        for f in ("this_game.txt", "compose.json"):
            if (cw / f).exists():
                shutil.copy(cw / f, dst / f)
        arc = rdir / "archive" / c.replace(":", "_")
        if arc.exists():
            for v in sorted(arc.iterdir()):
                (dst / "versions" / v.name).mkdir(parents=True)
                for f in ("harness/harness.py", "proposal.md"):
                    if (v / f).exists():
                        shutil.copy(v / f, dst / "versions" / v.name / Path(f).name)
        for e in sorted((rdir / "exports").glob(f"T{k}_g*")):
            shutil.copytree(e / "episodes", dst / "episodes" / e.name.split("_", 1)[1], dirs_exist_ok=True)
        (dst / "scores.json").write_text(json.dumps({"group_means": scores.get(t)}, indent=1))
    (ws / "TASK.md").write_text(OUTER_TASK)
    sys.path.insert(0, str(D.HERE.parents[2] / "sandbox"))
    import run_proposer
    from mb.baselines.metaharness.driver import take_slot
    slot = take_slot()
    try:
        rc = run_proposer.run(ws, rdir / "private" / "outer_proposer.jsonl", timeout=60 * 60)
    finally:
        slot.close()
    # read theta back; reject node code that breaks the harness rules
    g2 = json.loads(json.dumps(g))
    log = []
    for n in list(g2["nodes"]):
        f = ws / "theta" / "nodes" / f"{n}.py"
        if not f.exists():
            del g2["nodes"][n]
            log.append(f"deleted {n}")
            continue
        code = f.read_text()
        if code != g2["nodes"][n]["code"]:
            bad = problems(code)
            if bad:
                log.append(f"kept old code of {n}: {'; '.join(bad)[:200]}")
            else:
                g2["nodes"][n]["code"] = code
                log.append(f"new code for {n}")
        j = ws / "theta" / "nodes" / f"{n}.json"
        if j.exists():
            try:
                desc = json.loads(j.read_text()).get("desc")
                if desc and desc != g2["nodes"][n].get("desc"):
                    g2["nodes"][n]["desc"] = str(desc)[:2000]
                    log.append(f"new card for {n}")
            except Exception:
                pass
    for f in (ws / "theta" / "nodes").glob("*.py"):
        n = f.stem
        if n in g2["nodes"]:
            continue
        info = {}
        if (f.with_suffix(".json")).exists():
            try:
                info = json.loads(f.with_suffix(".json").read_text())
            except Exception:
                info = {}
        if problems(f.read_text()):
            log.append(f"rejected new node {n}: static check")
            continue
        g2["nodes"][n] = {"code": f.read_text(), "kind": info.get("kind", "module"), "desc": str(info.get("desc", ""))[:2000],
                          "role": info.get("role"), "entry": info.get("entry"), "params": info.get("params") or {},
                          "members": {}, "parents": [p for p in info.get("parents", []) if p in g2["nodes"]]}
        log.append(f"added node {n}")
    for n in g2["nodes"]:
        g2["nodes"][n]["parents"] = [p for p in g2["nodes"][n].get("parents", []) if p in g2["nodes"]]
    theta_out.mkdir(parents=True, exist_ok=True)
    (theta_out / "graph.json").write_text(json.dumps(g2))
    (theta_out / "meta.json").write_text(json.dumps(meta))
    for k in THETA_DOCS:
        src = ws / "theta" / k
        (theta_out / k).write_text(src.read_text()[:6000] if src.exists() else books.get(k, ""))
    if (ws / "changes.md").exists():
        shutil.copy(ws / "changes.md", theta_out / "changes.md")
    (theta_out / "import_log.txt").write_text("\n".join(log) + "\n")
    print(f"outer rc={rc}: " + "; ".join(log), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--theta", default="", help="with --test: which theta (r0, r1, ...); default the last")
    ap.add_argument("--remote", default=f"mailbox:{Path.home() / 'evo_b_mailbox'}")
    a = ap.parse_args()
    a.version, a.limit, a.n, a.graph = "B", None, 20, str(SEED_GRAPH)
    # the same settings as dep3_B (launch_test_simple.sh): --version B --simple --struct-hint --compose-free
    S.STRUCT_HINT, S.COMPOSE_FREE, S.NO_TRANSFER = False, False, False  # neutral: no checklists, our own compose text
    S.TASK_DESCRIBE = NEUTRAL_DESCRIBE
    D.TEST_EDIT_NOTE = neutral_edit_note(D.TEST_EDIT_NOTE)
    S.STRUCT_RETRIEVE, S.REPR_D = True, False   # structures still written for a new game; no 'build from a skeleton' note
    D.SIMPLE, D.GATE, D.SINGLE = True, False, False
    from mb.baselines.metaharness.driver import take_slot
    orig = S.Run.propose

    def propose(self, ws, tag):
        slot = take_slot()
        try:
            return orig(self, ws, tag)
        finally:
            slot.close()
    S.Run.propose = propose
    root = RUNS / a.run
    t0 = root / "theta" / "r0"
    if not (t0 / "graph.json").exists():
        t0.mkdir(parents=True, exist_ok=True)
        shutil.copy(SEED_GRAPH / "graph.json", t0 / "graph.json")
        shutil.copy(SEED_GRAPH / "meta.json", t0 / "meta.json")
        for k, v in PLAYBOOK_START.items():
            (t0 / k).write_text(v)
        (t0 / "structure_tree.md").write_text(initial_structure_tree(json.loads((SEED_GRAPH / "graph.json").read_text())))
    if a.test:
        last = (root / "theta" / a.theta) if a.theta else sorted((root / "theta").glob("r*"), key=lambda p: int(p.name[1:]))[-1]
        g, meta, books = load_theta(last)
        with_playbooks(books)
        out = RUNS / f"{a.run}_test_{last.name}"
        out.mkdir(exist_ok=True)
        (out / "theta_used.txt").write_text(str(last))
        tmp = out / "graph_src"
        tmp.mkdir(exist_ok=True)
        shutil.copy(last / "graph.json", tmp / "graph.json")
        shutil.copy(last / "meta.json", tmp / "meta.json")
        a.run, a.graph = out.name, str(tmp)
        type("MLDeploy", (NoRetrieval, D.Deploy), {})(a).loop()
        print("meta-test done", flush=True)
        return
    D.GROUPS = GROUPS
    for r in range(1, a.rounds + 1):
        tin, tout = root / "theta" / f"r{r - 1}", root / "theta" / f"r{r}"
        if (tout / "graph.json").exists():
            continue
        g, meta, books = load_theta(tin)
        with_playbooks(books)
        rdir = root / f"round{r}"
        inner = Inner(a, rdir, g)
        print(f"== round {r}: inner loops on {len(inner.tasks)} development tasks ({time.strftime('%H:%M')})", flush=True)
        inner.loop()
        sc = inner.group_scores()
        (rdir / "group_scores.json").write_text(json.dumps(sc, indent=1))
        print(f"round {r} group means: {json.dumps(sc)}", flush=True)
        outer(a, rdir, tin, tout, inner)
    print("meta-train done", flush=True)


if __name__ == "__main__":
    main()
