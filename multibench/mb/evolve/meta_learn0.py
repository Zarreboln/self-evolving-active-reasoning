"""Meta-learning theta from empty (user, 2026-11-28: the formal version).

theta (all files; Opus and Qwen are frozen):
  graph.json           the library: code components (skeletons and modules, each with its card `desc` and the games
                       that use it) and the games admitted so far (their harness, description and structure)
  structure_tree.md    how the admitted games are grouped by what they are, and which components each group uses
  compose_playbook.md  how to start a new game from the library            (read by compose, step 5)
  edit_playbook.md     how to modify the harness while the game is played  (read by every edit, step 4)
  experience.md        what each edit did: version, its proposal's title, the group mean before and after; appended
                       by code each round, read by the outer session only (it cannot rewrite it)
theta r0 is empty: no components, no games, empty documents. Round 1's composes are therefore written from nothing,
so round 1 evolves every development game from scratch.

Inner loop, one development task treated as new (its own entries hidden from theta, leave one out):
  support = a stream of its first 50 search problems (all 21 for the one task that has fewer), the same as a meta-test
            stream (user, 2026-11-28): probe 3 with the base agent, describe (structure profile), compose from theta,
            then the rest in 5 groups with an edit before groups 2 to 5, each used at once (deploy3 B --simple);
  query   = its 20 selection problems, played once by the final version (never seen by any session).
Outer loop, one Opus session per round: reads every inner run (versions, edits, traces, support group means, query
score, the base agent's query score) and rewrites theta: distils components from the round's harnesses, writes cards
(when to use, when not), rebuilds the structure tree, rewrites both playbooks. A game's harness is admitted to theta
only if it adapted well: its query score is above the base agent's and above the query score of the game's harness
already in theta, so theta keeps each game's best harness (gate, applied by code).
Meta-test: theta frozen; deploy3 B --simple on the 7 new tasks, with the final theta and with the empty theta r0.

    python -m mb.evolve.meta_learn0 --run mz2 --rounds 4
    python -m mb.evolve.meta_learn0 --run mz2 --test --theta r0|r4
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mb.evolve import deploy3 as D
from mb.evolve import meta_learn as M
from mb.evolve import orchestrate as O
from mb.evolve import remote
from mb.evolve import soft_tree3 as S
from mb.evolve.check import problems

RUNS = M.RUNS
EMPTY_GRAPH = {"nodes": {}, "leaves": {}, "vecs": {}, "descriptions": {}, "order": [], "affinity": {},
               "structures": {}, "configs": {}, "capabilities": {}}
EMPTY_META = {"scores": {}, "per_episode": {}, "last_export": {}, "start": {}, "used": {}, "leaf_cand": {}, "units": 0}
DOCS = {"structure_tree.md": "(empty: no games yet)\n", "compose_playbook.md": "(empty)\n", "edit_playbook.md": "(empty)\n"}
EXPERIENCE = "experience.md"             # written by code only
EXP_HEAD = "# Experience: what each edit did (appended by code; group means are the support problems' mean score)\n"
DEV_STREAM = Path.home() / "expb_inputs" / "dev_stream.json"   # first 50 search problems per development task
GROUPS = 5                                # as at meta-test: 4 edits

COMPOSE_EMPTY = """# Build a new game's first harness

A frozen open model plays games through harnesses (`run_episode(env, chat)`; `base_agent.py` is the plain starting
agent). Game `{tid}` is new: `this_game.txt` describes it and gives its structure, and `evidence/{tid}/` has a few
traces of the base agent on it. The library of earlier games is empty so far.

Write `harness.py` for game `{tid}`. Write `harness.md`: how the harness works, its main functions and what each
does, its parameters. Write `compose.json`: {{"used_nodes": [], "used_games": [], "notes": "<what the harness does>"}}.
No game or benchmark names or answers anywhere. `check_harness.py` checks the static rules; `replay_test.py`
replays this game's recorded episodes to it (`python replay_test.py harness.py`): it must pass.
"""

OUTER = """# Update the library that new games start from

A frozen code model (you, in other sessions) adapts a harness to each new game: it composes a first harness, then
modifies it before each later group of problems. A frozen open model plays through the harness. `theta/` is what those
sessions are given, and you maintain it:
- `theta/nodes/<id>.py` + `<id>.json`: the code components. In the json: `kind` (`workflow` = a skeleton with named
  `slots`, or `module`), `role`, `desc` = the component's **card** (what it does, when to use it, when not to),
  `members` = the games (`taskN`) whose harness it comes from or serves. Read by the compose session (step 4: pick
  components). A component should be real code that at least two admitted games share, generalised over their
  differences; it must pass `python check_harness.py <file>`.
- `theta/structure_tree.md`: how the games are grouped by what they are (goal, what is observed, what feedback comes)
  and which components each group uses. Read by the compose session (step 3: place the new game).
- `theta/compose_playbook.md`: read once by the compose session at the start of a new game. What it has then: the game's
  instructions, three traces of a plain agent, a short description and structure, and the library. What it decides:
  the first harness. Scope: how to go from those to a first harness (step 5).
- `theta/edit_playbook.md`: read by every online-edit session. What it has: the harness in use, its earlier versions
  and proposals, the traces played so far (no scores). What it decides: the next version. Scope: how to modify (step 6).
- `theta/games/taskN/`: the games admitted so far: `harness.py`, `harness.md`, `this_game.txt`, `query.txt`. Admission
  is decided by code, not by you: a game's adapted harness enters when it beats the plain agent on held-out problems
  and the game's harness already here; so each game keeps its best harness.
- `theta/experience.md`: every edit of every round so far: game, version, the edit's proposal title, the group mean
  before and after it; and each game's query score. Kept by code: read it, do not edit it.

`rounds/taskN/` holds this round's run of each development game, adapted as if new (its own entries were hidden):
`this_game.txt`, `compose.json`, `versions/<v>/harness.py` and `proposal.md` (v0 composed, then one per edit),
`episodes/<group>/<episode>/trace.md`, and `scores.json`: `support_group_means` (groups in play order), `query`
(the final version on 20 held-out problems), `base_query` (the plain agent on the same problems), `theta_query` (the
game's harness already in theta, if any) and `admitted`.
The aim for the next round: higher query scores and support curves that start higher and rise faster.

Rewrite `theta/` from this round's evidence: components (add, edit, merge, delete), cards, the structure tree and both
playbooks. Write `changes.md`: each change and its evidence (game, group, episode or score).

Rules: no game or benchmark names, no answers or instance-specific content anywhere in `theta/`; general knowledge is
fine. Keep cards and playbooks short: they are read at the start of every session.
"""


def gname(order, x):
    """The name every session uses for a game: the compose session sees earlier games as taskN (Deploy.tid)."""
    return M.tid_of(x)


class Inner0(M.Inner):
    """M.Inner (support play on the search split, leave one out) plus a query evaluation of the final version."""

    def __init__(self, a, rdir, g):
        super().__init__(a, rdir, g)
        stream = json.loads(DEV_STREAM.read_text())
        self.problems = {t: [(t, i) for i in stream[t]] for t in self.tasks}

    def run_and_query(self, k, t, g, meta):
        f = self.dir / "private" / f"T{k}_result.json"
        if f.exists():                                                   # resumed run: this task is finished
            return json.loads(f.read_text())
        self.run_task(k, t, g, meta)
        c = self.cid(t)
        cur = (self.done(f"T{k}_current") or {}).get("current", "v0")
        hp = self.vdir(c, cur) / "harness" / "harness.py"
        q = O.evaluate(self.a.run, f"{self.dir.name}_T{k}_{cur}", hp, split="selection", n=20, export=False,
                       smoke=False, cells=[t])
        res = {"task": t, "final": cur, "query": q.get("mean_score"), "base_query": base_query(self.a, t)}
        (self.dir / "private" / f"T{k}_result.json").write_text(json.dumps(res, indent=1))
        print(f"{t}: final {cur}, query {res['query']} (base {res['base_query']})", flush=True)
        return res

    def loop(self):
        S.NO_TRANSFER = not (self.g0["nodes"] or self.g0["leaves"])        # empty library: compose from nothing
        with ThreadPoolExecutor(len(self.tasks)) as ex:
            fs = [ex.submit(self.run_and_query, k, t, M.leave_one_out(self.g0, t), json.loads(json.dumps(EMPTY_META)))
                  for k, t in enumerate(self.tasks, 1)]
            return [f.result() for f in fs]


def norm_slots(sl):
    """Cards may list slot names; the library expects {name: {"default": node or None, ...}}."""
    if isinstance(sl, list):
        return {str(x): {"default": None} for x in sl}
    if isinstance(sl, dict):
        return {k: (v if isinstance(v, dict) else {"default": None}) for k, v in sl.items()}
    return {}


def title(md):
    """The first non-empty line of a proposal, without markdown heading marks."""
    for ln in md.splitlines():
        if ln.strip():
            return ln.strip().lstrip("#").strip()[:160]
    return "(no proposal)"


def experience(inner, r, order, groups, results, admitted, prev_q):
    """This round's lines for theta/experience.md: every edit (version, proposal title, group mean before -> after)
    and each game's query result. Built by code from the round's records and our private scores."""
    lines = [f"\n## Round {r}\n"]
    for k, t in enumerate(inner.tasks, 1):
        c, gm = inner.cid(t), (groups.get(t) or [])
        f2 = lambda x: "?" if x is None else f"{x:.2f}"
        lines.append(f"### {gname(order, t)}\n")
        vers = [(inner.done(f"T{k}_g{j}_done") or {}).get("current") for j in range(1, GROUPS + 1)]
        lines.append(f"- group means: {' -> '.join(f2(x) for x in gm)} (versions {' / '.join(v or '?' for v in vers)})")
        for j in range(2, GROUPS + 1):
            v, before, after = vers[j - 1], gm[j - 2] if len(gm) >= j - 1 else None, gm[j - 1] if len(gm) >= j else None
            if not v or v == vers[j - 2]:
                lines.append(f"- edit before group {j}: no new version, group {f2(before)} -> {f2(after)}")
                continue
            pf = inner.vdir(c, v) / "proposal.md"
            ttl = title(pf.read_text()) if pf.exists() else "(no proposal)"
            lines.append(f"- edit before group {j} -> {v}: \"{ttl}\"; group {f2(before)} -> {f2(after)}")
        res = results[k - 1]
        lines.append(f"- query: final {res['final']} {f2(res['query'])}, plain agent {f2(res['base_query'])}, "
                     f"harness in theta before {f2(prev_q[t]) if t in prev_q else 'none'}; admitted: {'yes' if admitted[t] else 'no'}\n")
    return "\n".join(lines) + "\n"


def base_query(a, t):
    """The base agent's score on the task's 20 selection problems (cached per run)."""
    f = RUNS / a.run / "base_query.json"
    cache = json.loads(f.read_text()) if f.exists() else {}
    if t not in cache:
        r = O.evaluate(a.run, f"base_{t.replace(':', '_')}", S.BASE_AGENT, split="selection", n=20, export=False,
                       smoke=False, cells=[t])
        cache = json.loads(f.read_text()) if f.exists() else {}
        cache[t] = r.get("mean_score")
        f.write_text(json.dumps(cache, indent=1))
    return cache[t]


def outer(a, rdir, theta_in, theta_out, inner, results):
    g, meta, books = M.load_theta(theta_in)
    order = list(dict.fromkeys(list(g["order"]) + inner.tasks))     # stable game numbers across rounds
    ws = rdir / "outer_ws"
    shutil.rmtree(ws, ignore_errors=True)
    (ws / "theta" / "nodes").mkdir(parents=True)
    for n, nd in g["nodes"].items():
        (ws / "theta" / "nodes" / f"{n}.py").write_text(nd["code"])
        info = {k: nd.get(k) for k in ("kind", "desc", "role", "entry", "params", "slots", "parents") if k in nd}
        info["members"] = [gname(order, x) for x in nd.get("members", {}) if x in order]
        (ws / "theta" / "nodes" / f"{n}.json").write_text(json.dumps(info, indent=1))
    for k, v in books.items():
        (ws / "theta" / k).write_text(v)
    for x in g["order"]:
        d = ws / "theta" / "games" / gname(order, x)
        d.mkdir(parents=True)
        d.joinpath("harness.py").write_text(g["leaves"][x]["code"])
        d.joinpath("harness.md").write_text(g["leaves"][x].get("doc", ""))
        d.joinpath("this_game.txt").write_text(g["descriptions"].get(x, ""))
    shutil.copy(S.HERE / "check.py", ws / "check_harness.py")
    for f in ("harness_lib.py", "mock_env.py"):
        shutil.copy(S.HERE / "ws_template" / f, ws / f)
    groups = inner.group_scores()
    prev_q = dict(g.get("leaf_query", {}))
    exp_in = (Path(theta_in) / EXPERIENCE).read_text() if (Path(theta_in) / EXPERIENCE).exists() else EXP_HEAD
    admitted = {}
    for k, t in enumerate(inner.tasks, 1):
        r = results[k - 1]
        ok = (r["query"] is not None and r["base_query"] is not None and r["query"] > r["base_query"]
              and (t not in prev_q or prev_q[t] is None or r["query"] > prev_q[t]))
        admitted[t] = ok
        dst = ws / "rounds" / gname(order, t)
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
        (dst / "scores.json").write_text(json.dumps({"support_group_means": groups.get(t), "query": r["query"],
                                                     "base_query": r["base_query"], "theta_query": prev_q.get(t),
                                                     "admitted": ok}, indent=1))
    # admit games by code (before the session, so it sees them in theta/games)
    g2 = json.loads(json.dumps(g))
    for k, t in enumerate(inner.tasks, 1):
        if not admitted[t]:
            continue
        r = results[k - 1]
        c = inner.cid(t)
        v = inner.vdir(c, r["final"])
        g2["leaves"][t] = {"code": (v / "harness" / "harness.py").read_text(), "doc": (v / "harness.md").read_text()
                           if (v / "harness.md").exists() else ""}
        g2.setdefault("leaf_query", {})[t] = r["query"]
        tg = rdir / "workspaces" / f"T{k}_compose" / "this_game.txt"
        g2["descriptions"][t] = tg.read_text() if tg.exists() else ""
        try:
            g2.setdefault("structures", {})[t] = inner.structure(f"T{k}_probe")
        except Exception:
            pass
        if t not in g2["order"]:
            g2["order"].append(t)
        d = ws / "theta" / "games" / gname(order, t)
        d.mkdir(parents=True, exist_ok=True)
        d.joinpath("harness.py").write_text(g2["leaves"][t]["code"])
        d.joinpath("harness.md").write_text(g2["leaves"][t]["doc"])
        d.joinpath("this_game.txt").write_text(g2["descriptions"][t])
    for x in g2["order"]:
        d = ws / "theta" / "games" / gname(order, x)
        if d.exists():
            d.joinpath("query.txt").write_text(f"{g2.get('leaf_query', {}).get(x)}\n")
    exp = exp_in + experience(inner, int(Path(theta_out).name[1:]), order, groups, results, admitted, prev_q)
    (ws / "theta" / EXPERIENCE).write_text(exp)
    (ws / "TASK.md").write_text(OUTER)
    sys.path.insert(0, str(S.HERE.parents[2] / "sandbox"))
    import run_proposer
    from mb.baselines.metaharness.driver import take_slot
    slot = take_slot()
    try:
        rc = run_proposer.run(ws, rdir / "private" / "outer_proposer.jsonl", timeout=60 * 60)
    finally:
        slot.close()
    # read the components back; members map gameN -> task
    back = {gname(order, x): x for x in order}
    log, nodes = [], {}
    for f in sorted((ws / "theta" / "nodes").glob("*.py")):
        n = f.stem
        try:
            info = json.loads(f.with_suffix(".json").read_text()) if f.with_suffix(".json").exists() else {}
        except Exception:
            info = {}
        code = f.read_text()
        bad = problems(code) or ([] if info else ["no card (.json) next to the code"])
        if bad:
            if n in g["nodes"]:
                nodes[n] = g["nodes"][n]
                log.append(f"kept old {n}: {'; '.join(bad)[:120]}")
            else:
                log.append(f"rejected {n}: {'; '.join(bad)[:120]}")
            continue
        mem = info.get("members") or []
        mem = mem if isinstance(mem, list) else list(mem)
        nodes[n] = {"code": code, "kind": info.get("kind", "module"), "desc": str(info.get("desc", ""))[:2000],
                    "role": info.get("role"), "entry": info.get("entry"), "params": info.get("params") or {},
                    "slots": norm_slots(info.get("slots")), "parents": info.get("parents") or [],
                    "members": {back[m]: 1 for m in mem if m in back}}
        log.append(("new " if n not in g["nodes"] else "kept/edited ") + n)
    for n in nodes:
        nodes[n]["parents"] = [p for p in nodes[n]["parents"] if p in nodes]
    log += [f"deleted {n}" for n in g["nodes"] if n not in nodes]
    g2["nodes"] = nodes
    theta_out.mkdir(parents=True, exist_ok=True)
    (theta_out / "graph.json").write_text(json.dumps(g2))
    (theta_out / "meta.json").write_text(json.dumps(meta))
    for k in DOCS:
        src = ws / "theta" / k
        (theta_out / k).write_text(src.read_text()[:6000] if src.exists() else books.get(k, ""))
    (theta_out / EXPERIENCE).write_text(exp)            # code's copy, whatever the session did to its own
    if (ws / "changes.md").exists():
        shutil.copy(ws / "changes.md", theta_out / "changes.md")
    (theta_out / "round_summary.json").write_text(json.dumps({"admitted": admitted, "results": results,
                                                              "support_group_means": groups}, indent=1))
    (theta_out / "import_log.txt").write_text("\n".join(log) + "\n")
    print(f"outer rc={rc}; admitted {sum(admitted.values())}/{len(admitted)}; " + "; ".join(log), flush=True)


def setup(a):
    a.version, a.limit, a.n = "B", None, 20
    S.STRUCT_HINT, S.COMPOSE_FREE = False, False
    S.TASK_DESCRIBE = M.NEUTRAL_DESCRIBE
    D.TEST_EDIT_NOTE = M.neutral_edit_note(D.TEST_EDIT_NOTE)
    S.STRUCT_RETRIEVE, S.REPR_D = True, False
    D.SIMPLE, D.GATE, D.SINGLE = True, False, False
    O.REMOTE, O.CELLS = remote.make(a.remote), []
    from mb.baselines.metaharness.driver import take_slot
    orig = S.Run.propose

    def propose(self, ws, tag):
        slot = take_slot()
        try:
            return orig(self, ws, tag)
        finally:
            slot.close()
    S.Run.propose = propose


def with_docs(books):
    """The compose and edit prompts carry theta's playbooks; the compose prompt for an empty library has its own text."""
    M.with_playbooks({"compose_playbook.md": books["compose_playbook.md"], "edit_playbook.md": books["edit_playbook.md"],
                      "structure_tree.md": books.get("structure_tree.md", "")})
    esc = lambda t: t.replace("{", "{{").replace("}", "}}")
    S.TASK_COMPOSE_NONE = COMPOSE_EMPTY + "\n## Playbook: how to start a new game (learned)\n\n" + esc(books["compose_playbook.md"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--theta", default="")
    ap.add_argument("--remote", default=f"mailbox:{Path.home() / 'evo_b_mailbox'}")
    a = ap.parse_args()
    setup(a)
    root = RUNS / a.run
    t0 = root / "theta" / "r0"
    if not (t0 / "graph.json").exists():
        t0.mkdir(parents=True, exist_ok=True)
        (t0 / "graph.json").write_text(json.dumps(EMPTY_GRAPH))
        (t0 / "meta.json").write_text(json.dumps(EMPTY_META))
        for k, v in DOCS.items():
            (t0 / k).write_text(v)
        (t0 / EXPERIENCE).write_text(EXP_HEAD)
    if a.test:
        last = (root / "theta" / a.theta) if a.theta else sorted((root / "theta").glob("r*"), key=lambda p: int(p.name[1:]))[-1]
        g, meta, books = M.load_theta(last)
        with_docs(books)
        S.NO_TRANSFER = not (g["nodes"] or g["leaves"])
        out = RUNS / f"{a.run}_test_{last.name}"
        (out / "graph_src").mkdir(parents=True, exist_ok=True)
        shutil.copy(last / "graph.json", out / "graph_src" / "graph.json")
        shutil.copy(last / "meta.json", out / "graph_src" / "meta.json")
        a.run, a.graph = out.name, str(out / "graph_src")
        type("MLDeploy0", (M.NoRetrieval, D.Deploy), {})(a).loop()
        print("meta-test done", flush=True)
        return
    D.GROUPS = GROUPS
    for r in range(1, a.rounds + 1):
        tin, tout = root / "theta" / f"r{r - 1}", root / "theta" / f"r{r}"
        if (tout / "graph.json").exists():
            continue
        g, meta, books = M.load_theta(tin)
        with_docs(books)
        rdir = root / f"round{r}"
        inner = Inner0(a, rdir, g)
        print(f"== round {r}: {len(g['nodes'])} components, {len(g['leaves'])} games in theta", flush=True)
        results = inner.loop()
        outer(a, rdir, tin, tout, inner, results)
    print("meta-train done", flush=True)


if __name__ == "__main__":
    main()
