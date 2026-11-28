"""One-shot writing on the development tasks (user, 2026-11-28): treat each development task as a new task and
let the code model write its harness once, as the no-transfer control does on the test tasks (deploy3 --no-transfer
--struct-hint --compose-free): three probe traces of the base agent, the description + structure + capabilities it
writes from them, the role checklist, no shared code. The harness is then frozen and scored on the task's 20 search
problems (the ones the evolution loop scored on) and 20 selection problems (held out from both).

Probe traces: the base agent's (textarena_standard) episodes on the first three search problems, taken from the
evolution run's c000 (the same agent and problems; nothing is replayed).

    python -m mb.evolve.dev_oneshot --run dev1 --graph ~/evo_b_runs/ours3_mh/state/v020
    python -m mb.evolve.dev_oneshot --run dev1 --graph ... --report
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mb.evolve import deploy3 as D
from mb.evolve import orchestrate as O
from mb.evolve import remote
from mb.evolve import soft_tree3 as S
from mb.evolve.soft_tree3 import embed

RUNS = Path.home() / "evo_b_runs"
# the evolution run each development task's leaf came from (mh_import.json), and so its c000 traces
SOURCE = {k: Path(v[0]).expanduser() for k, v in json.loads((RUNS / "mh_import.json").read_text()).items()}


class DevOneShot(D.Deploy):
    def __init__(self, a):
        self.a, self.dir = a, S.RUNS / a.run
        for d in ("state", "private", "rounds", "exports", "workspaces", "tmp"):
            (self.dir / d).mkdir(parents=True, exist_ok=True)
        self.box = remote.make(a.remote)
        self.tasks = [t for t in SOURCE if not a.tasks or t in a.tasks.split(",")]
        self.cells = D.DEV_CELLS + [self.cid(t) for t in SOURCE]
        self.units = 0

    @staticmethod
    def cid(task):
        return f"dev:{task}"

    def seed_probe(self, k, task):
        tag = f"T{k}_probe"
        dest = self.dir / "exports" / tag / "episodes"
        if self.done(f"{tag}_played"):
            return
        eps = sorted((SOURCE[task] / "archive" / "c000" / "episodes").glob("*/trace.md"))[:D.PROBE]
        assert len(eps) == D.PROBE, (task, len(eps))
        for tr in eps:
            (dest / tr.parent.name).mkdir(parents=True, exist_ok=True)
            shutil.copy(tr, dest / tr.parent.name / "trace.md")
        self.record(f"{tag}_played", {"outcome": f"{D.PROBE} base-agent search episodes from {SOURCE[task].name}/c000",
                                      "episodes": [t.parent.name for t in eps]})

    def write_one(self, k, task, g, meta):
        c, tp = self.cid(task), f"T{k}"
        self.seed_probe(k, task)
        if c not in g["vecs"]:
            desc, caps = self.describe(c, f"{tp}_probe")
            vecs = embed([desc] + caps)
            g["vecs"][c], g["descriptions"][c] = vecs[0], desc
            g.setdefault("structures", {})[c] = self.structure(f"{tp}_probe")
            g.setdefault("capabilities", {})[c] = [{"capability": t, "vec": v} for t, v in zip(caps, vecs[1:])]
        if not self.vdir(c, "v0").exists():
            code, used, doc = self.compose(f"{tp}_compose", c, g, meta, {}, {}, {})
            self.v_add(c, "v0", None, code, doc, "Written once from the probe, no shared code.\n")
            self.record(f"{tp}_compose_used", {"outcome": f"used {sorted(used)}"})
        hp = self.vdir(c, "v0") / "harness" / "harness.py"
        out = {}
        for split in ("search", "selection"):
            r = O.evaluate(self.a.run, f"{tp}_v0", hp, split=split, n=20, export=False, smoke=False, cells=[task])
            (self.dir / "private" / f"{tp}_{split}.json").write_text(json.dumps(r, indent=1))
            out[split] = r.get("mean_score")
        self.record(f"{tp}_done", {"outcome": json.dumps(out)})
        print(f"{task}: {out}", flush=True)

    def loop(self):
        g, meta = self.start_graph()
        with ThreadPoolExecutor(len(self.tasks)) as ex:
            for f in [ex.submit(self.write_one, k, t, json.loads(json.dumps(g)), json.loads(json.dumps(meta)))
                      for k, t in enumerate(self.tasks, 1)]:
                f.result()
        print("all development tasks done", flush=True)

    def report(self):
        rows = {}
        for k, t in enumerate(self.tasks, 1):
            r = {s: json.loads((self.dir / "private" / f"T{k}_{s}.json").read_text()).get("mean_score")
                 for s in ("search", "selection") if (self.dir / "private" / f"T{k}_{s}.json").exists()}
            src = SOURCE[t]
            ch = json.loads((src / "chosen.json").read_text()) if (src / "chosen.json").exists() else {}
            c000 = json.loads((src / "archive" / "c000" / "meta.json").read_text()).get("scores", {}).get("mean_score")
            best_search = max((json.loads(p.read_text()).get("scores") or {}).get("mean_score") or 0
                              for p in (src / "archive").glob("c*/meta.json"))
            rows[t] = {"oneshot": r, "evolved": {"start": c000, "best_search": best_search,
                       "chosen": ch.get("best"), "chosen_selection": (ch.get("selection") or {}).get(ch.get("best"))}}
        (self.dir / "report.json").write_text(json.dumps(rows, indent=1))
        print(f"{'task':28}{'base':>7}{'evolved search':>16}{'evolved sel':>13}{'one-shot search':>17}{'one-shot sel':>14}")
        for t, v in rows.items():
            e, o = v["evolved"], v["oneshot"]
            f = lambda x: f"{x:.3f}" if isinstance(x, (int, float)) else "-"
            print(f"{t:28}{f(e['start']):>7}{f(e['best_search']):>16}{f(e['chosen_selection']):>13}"
                  f"{f(o.get('search')):>17}{f(o.get('selection')):>14}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--graph", required=True, help="only for the run's bookkeeping; nothing of it is shown")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--remote", default=f"mailbox:{Path.home() / 'evo_b_mailbox'}")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    a.version, a.limit, a.n = "A", None, 20
    S.NO_TRANSFER = S.STRUCT_HINT = S.STRUCT_RETRIEVE = True
    S.COMPOSE_FREE = True
    O.REMOTE, O.CELLS = remote.make(a.remote), []
    # share the proposer slots with the running official Meta-Harness loops (Docker VM memory)
    from mb.baselines.metaharness.driver import take_slot
    orig = S.Run.propose

    def propose(self, ws, tag):
        slot = take_slot()
        try:
            return orig(self, ws, tag)
        finally:
            slot.close()
    S.Run.propose = propose
    r = DevOneShot(a)
    r.report() if a.report else r.loop()


if __name__ == "__main__":
    main()
