"""Transfer matrix (user, 2026-11-28): how well does each development task's own harness play each test task, as is?

Rows: the base agent and the harness of each development task in the graph (its leaf: the harness imported from
that task's Meta-Harness run). Columns: the test tasks. Each cell plays the test task's first group of problems
(the same problems as group 1 of the deploy3 runs, so the cells compare with the composed versions there) once.
No model writes anything: every harness is played unchanged. Qwen time only.

    python -m mb.evolve.transfer_matrix ~/evo_b_runs/ours3_mh/state/v020 [--report]

Scores are read only by --report (from the mailbox's private results), never by anything a method sees.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mb.evolve import remote
from mb.evolve import deploy3 as D
from mb.evolve import soft_tree3 as S

RUN = "xfer"
BOX = remote.make(f"mailbox:{Path.home() / 'evo_b_mailbox'}")


def group1(items):
    """The first group of problems after the probe, as deploy3.run_task splits them."""
    rest = items[D.PROBE:]
    size = len(rest) / D.GROUPS
    return rest[:round(size)]


def rows(g):
    out = {"base": S.BASE_AGENT.read_text()}
    for x in g["order"]:
        out[x] = g["leaves"][x]["code"]
    return out


def cells(order):
    """{test task: {cell: [instances]}} for each test task's first group."""
    out = {}
    for t, items in order.items():
        by = {}
        for cell, inst in group1([tuple(p) for p in items]):
            by.setdefault(cell, []).append(inst)
        out[t] = by
    return out


def slug(x):
    return x.replace(":", "_")


def main():
    state = Path(sys.argv[1]).expanduser()
    g = json.loads((state / "graph.json").read_text())
    order = json.loads(D.ORDER.read_text())
    work = Path.home() / "evo_b_runs" / RUN
    (work / "harness").mkdir(parents=True, exist_ok=True)
    rws, cls = rows(g), cells(order)
    jobs = []
    for r, code in rws.items():
        hp = work / "harness" / f"{slug(r)}.py"
        hp.write_text(code)
        for t, by in cls.items():
            for cell, inst in by.items():
                jobs.append((f"{RUN}/{slug(r)}/{t}/{slug(cell)}", str(hp), cell, inst, r, t))
    if "--report" in sys.argv:
        return report(jobs, list(rws), list(cls))
    print(f"{len(jobs)} plays, {sum(len(j[3]) for j in jobs)} episodes", flush=True)

    def one(j):
        key, hp, cell, inst, r, t = j
        remote.play(BOX, key, hp, cell, "test", inst, visible_only=True)
        print(f"done {r} on {t} ({cell}, {len(inst)})", flush=True)

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, jobs))
    print("all plays done", flush=True)


def report(jobs, row_ids, tasks):
    res = {}
    for key, _, cell, inst, r, t in jobs:
        f = BOX.repo / "play_results" / key / "private.json"
        if not f.exists():
            continue
        p = json.loads(f.read_text())
        for e in (p.get("per_episode") or {}).values():
            s = res.setdefault((r, t), [0.0, 0, 0])
            s[0] += float(e.get("score") or 0.0)
            s[1] += 1
            s[2] += bool(e.get("error"))
    out = {r: {t: (round(res[(r, t)][0] / res[(r, t)][1], 3) if (r, t) in res else None) for t in tasks}
           for r in row_ids}
    errs = {r: {t: (res[(r, t)][2], res[(r, t)][1]) if (r, t) in res else None for t in tasks} for r in row_ids}
    path = Path.home() / "evo_b_runs" / RUN / "matrix.json"
    path.write_text(json.dumps({"scores": out, "errors_of_episodes": errs}, indent=1))
    w = max(len(r) for r in row_ids)
    print(" " * w + "".join(f"{t[:14]:>16}" for t in tasks))
    for r in row_ids:
        print(f"{r:{w}}" + "".join(f"{(out[r][t] if out[r][t] is not None else '-'):>16}" for t in tasks))
    print(f"\nwritten {path}")


if __name__ == "__main__":
    main()
