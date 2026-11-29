"""The official Meta-Harness loop (reference_examples/terminal_bench_2/meta_harness.py run_evolve), on our tasks.

Per run:  Phase 0  the baseline (seed) is scored on the search problems; the frontier is seeded from it.
          Phase 1..N  per iteration: build the workspace (all agents, logs, jobs), one proposer session with the
          official skill and task prompt, read logs/pending_eval.json, validate (static rules) + smoke + benchmark
          each candidate, update frontier_val.json and evolution_summary.jsonl as the official code does.
Scoring goes through mb.evolve.orchestrate (mailbox -> ORCD), the same as every other method; the final selection
and test are experiment B's (orchestrate.final). See __init__.py for what is official and what is adapted.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

from mb.baselines.metaharness import official as OFF
from mb.evolve import orchestrate as O
from mb.evolve import remote
from mb.evolve.check import problems

SANDBOX = Path(__file__).resolve().parents[4] / "sandbox"
# The Docker VM has 8.3 GB; ten concurrent proposer containers were OOM-killed (rc 137, 2026-11-28), so at most
# SLOTS proposer sessions run at once across all runs (file locks); the others wait.
SLOTS = int(os.environ.get("PROPOSER_SLOTS", "4"))   # 2026-11-28: 4 at once, each container capped at 2 GB
SLOT_DIR = O.RUNS / ".mhoff_slots"


def take_slot():
    import fcntl
    SLOT_DIR.mkdir(exist_ok=True)
    allowed = [int(x) for x in os.environ.get("PROPOSER_SLOT_IDS", "").split(",") if x.strip()] or range(SLOTS)
    while True:
        for k in allowed:                     # PROPOSER_SLOT_IDS limits a run to some slots (priority, 2026-11-28)
            f = open(SLOT_DIR / f"slot{k}.lock", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return f
            except BlockingIOError:
                f.close()
        time.sleep(30)
N_TEST = {"twentyq:basic-people": 17, "twentyq:basic-places": 17, "twentyq:basic-things": 17}   # as official_test


def interface_md():
    t = (O.TEMPLATE / "TASK_template.md").read_text()
    i = t.index("## The interface"); j = t.index("## How to read the evidence")
    s = t[i:j].replace("`harness/harness.py` must define", "Each agent file must define")
    return "# Interface\n" + s.format(chat_cap=O.CHAT_CAP)[len("## The interface"):]


class Run:
    def __init__(self, a):
        self.a = a
        self.root = O.RUNS / a.run
        self.archive = O.Archive(a.run)
        self.logs = self.root / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.frontier = self.logs / "frontier_val.json"
        self.summary = self.logs / "evolution_summary.jsonl"

    # ---- official bookkeeping (meta_harness.py update_frontier / update_evolution_summary) ----
    def per_task(self, m):
        s = m.get("scores") or {}
        return s.get("per_task") or {O.CELLS[0]: s.get("mean_score", 0.0)}

    def update_frontier(self, results):
        fr = json.loads(self.frontier.read_text()) if self.frontier.exists() else {}
        for name, (per, avg) in results.items():
            for t, r in per.items():
                if r > fr.get(t, {}).get("pass_rate", -1):
                    fr[t] = {"best_agent": name, "pass_rate": r}
            if avg > fr.get("_best", {}).get("avg_pass_rate", -1):
                fr["_best"] = {"agent": name, "avg_pass_rate": avg}
        self.frontier.write_text(json.dumps(fr, indent=2))

    def update_summary(self, it, cands, results, propose_time=None, bench_time=None, metrics=None):
        fr = json.loads(self.frontier.read_text()) if self.frontier.exists() else {}
        best = fr.get("_best", {}).get("avg_pass_rate", 0)
        metrics = metrics or {}
        with self.summary.open("a") as f:
            for i, c in enumerate(cands):
                per, avg = results.get(c["name"], ({}, 0))
                row = {"iteration": it, "agent": c["name"], "path": f"agents/{c['name']}.py",
                       "avg_pass_rate": round(avg, 3), "per_task": {k: round(v, 3) for k, v in per.items()},
                       "hypothesis": c.get("hypothesis", ""), "changes": c.get("changes", ""),
                       "delta": round(avg - best, 3) if best else None,
                       "outcome": f"{avg:.1%} ({avg - best:+.1%})" if avg > 0 else "failed"}
                if i == 0 and propose_time is not None:
                    row["timing_s"] = {"propose": round(propose_time, 1),
                                       "bench": round(bench_time, 1) if bench_time else None}
                if c["name"] in metrics:
                    row["rollout_metrics"] = metrics[c["name"]]
                f.write(json.dumps(row) + "\n")

    def metrics(self, cid):
        d = self.archive.dir / cid
        files = sorted((d / "cells").glob("*/scores.json")) if (d / "cells").exists() else [d / "scores.json"]
        out = {"episodes": 0, "policy_calls": 0, "policy_out_tok": 0}
        for f in files:
            s = json.loads(f.read_text())
            for k in out:
                out[k] += s.get(k) or 0
        if out["episodes"]:
            out["calls_per_episode"] = round(out["policy_calls"] / out["episodes"], 1)
            out["out_tok_per_episode"] = round(out["policy_out_tok"] / out["episodes"])
        return out

    # ---- workspace: everything the official proposer sees in its EVOLVE_DIR ----
    def names(self):
        return {m["id"]: m.get("name", "baseline" if m["id"] == "c000" else m["id"]) for m in self.archive.all()}

    def workspace(self, it):
        ws = self.root / "workspaces" / f"iter{it:03d}"
        if ws.exists():
            shutil.rmtree(ws)
        (ws / "agents").mkdir(parents=True)
        (ws / "logs").mkdir()
        for f in ("harness_lib.py", "mock_env.py"):
            shutil.copy(O.TEMPLATE / f, ws / f)
        shutil.copy(O.HERE / "check.py", ws / "check_harness.py")
        (ws / "INTERFACE.md").write_text(interface_md())
        names = self.names()
        for m in self.archive.all():
            src = self.archive.dir / m["id"]
            shutil.copy(src / "harness" / "harness.py", ws / "agents" / f"{names[m['id']]}.py")
            if not m.get("valid"):
                continue
            job = ws / "jobs" / names[m["id"]]
            job.mkdir(parents=True)
            for sub in ("episodes", "cells"):
                if (src / sub).exists():
                    shutil.copytree(src / sub, job / sub)
            if (src / "scores.json").exists():
                shutil.copy(src / "scores.json", job / "scores.json")
        for f in (self.frontier, self.summary):
            if f.exists():
                shutil.copy(f, ws / "logs" / f.name)
        return ws

    # ---- one candidate: validate + smoke + benchmark ----
    def score(self, m):
        src = (self.archive.dir / m["id"] / "harness" / "harness.py").read_text()
        if bad := problems(src):
            m.update(valid=False, reason="static check: " + "; ".join(bad)[:300])
            self.archive.save(m)
            print(f"  {m['id']} ({m.get('name')}): rejected locally: {m['reason']}", flush=True)
            return None
        O.score_candidate(self.a.run, self.archive, m, self.a.n)
        m = json.loads((self.archive.dir / m["id"] / "meta.json").read_text())
        return m if m.get("valid") else None

    def baseline(self):
        if (self.archive.dir / "c000" / "meta.json").exists():
            return
        (self.archive.dir / "c000" / "harness").mkdir(parents=True, exist_ok=True)
        shutil.copy(O.HERE / "seeds" / f"{self.a.seed}.py", self.archive.dir / "c000" / "harness" / "harness.py")
        print("Phase 0: baseline", flush=True)
        m = self.score({"id": "c000", "name": "baseline", "parent": None, "valid": False})
        if m:
            per = self.per_task(m)
            self.update_frontier({"baseline": (per, m["scores"]["mean_score"])})

    def loop(self):
        O.REMOTE.sync_code(O.HERE)
        self.baseline()
        done_iters = self.logs / "iterations.json"
        state = json.loads(done_iters.read_text()) if done_iters.exists() else {"done": 0}
        sys.path.insert(0, str(SANDBOX))
        import run_proposer
        while state["done"] < self.a.rounds:
            it = state["done"] + 1
            priv = self.root / "private" / f"iter{it:03d}"
            priv.mkdir(parents=True, exist_ok=True)
            fr = json.loads(self.frontier.read_text()) if self.frontier.exists() else {}
            print(f"Iteration {it}: frontier={fr.get('_best', {}).get('agent')} @ "
                  f"{fr.get('_best', {}).get('avg_pass_rate')}", flush=True)
            proposed = priv / "proposed.json"
            if proposed.exists():
                p = json.loads(proposed.read_text())
                print("  resuming after the proposer", flush=True)
            else:
                ws = self.workspace(it)
                log = priv / "proposer.jsonl"
                slot = take_slot()
                t0 = time.time()
                rc = run_proposer.run(ws, log, timeout=OFF.TIMEOUT, prompt=OFF.task_prompt(it, len(O.CELLS), self.a.n),
                                      system=OFF.system_prompt(len(O.CELLS), self.a.n), effort=OFF.EFFORT,
                                      env=OFF.ENV)
                slot.close()
                pend = ws / "logs" / "pending_eval.json"
                cands = json.loads(pend.read_text()).get("candidates", []) if pend.exists() else []
                existing = set(self.names().values())
                kept = []
                for c in cands:
                    name = re.sub(r"[^A-Za-z0-9_]", "_", str(c.get("name", "")))[:60]
                    f = ws / "agents" / f"{name}.py"
                    if not name or name in existing or not f.exists():
                        print(f"  candidate {c.get('name')!r}: no new agents/<name>.py, skipped", flush=True)
                        continue
                    cid = f"c{len(self.archive.all()) + len(kept):03d}"
                    d = self.archive.dir / cid / "harness"
                    d.mkdir(parents=True, exist_ok=True)
                    shutil.copy(f, d / "harness.py")
                    (self.archive.dir / cid / "proposal.md").write_text(
                        f"# {name}\n\nHypothesis: {c.get('hypothesis', '')}\n\nChanges: {c.get('changes', '')}\n")
                    kept.append({"id": cid, "name": name, "hypothesis": c.get("hypothesis", ""),
                                 "changes": c.get("changes", ""), "expected_efficiency": c.get("expected_efficiency", "")})
                p = {"iteration": it, "proposer_rc": rc, "proposer_cost_usd_equiv": O.proposer_cost(log) if log.exists() else None,
                     "propose_seconds": round(time.time() - t0), "candidates": kept}
                proposed.write_text(json.dumps(p, indent=1))
            print(f"  proposer rc={p['proposer_rc']} cost≈${p['proposer_cost_usd_equiv']} in {p['propose_seconds']}s; "
                  f"{len(p['candidates'])} candidate(s)", flush=True)
            if not p["candidates"]:
                print("  FAIL proposer returned no candidates", flush=True)
            else:
                t0 = time.time()
                results, mets = {}, {}
                for c in p["candidates"]:
                    meta = self.archive.dir / c["id"] / "meta.json"
                    m = json.loads(meta.read_text()) if meta.exists() and json.loads(meta.read_text()).get("scores") \
                        else self.score({"id": c["id"], "name": c["name"], "parent": None, "valid": False,
                                         "iteration": it, "hypothesis": c["hypothesis"], "changes": c["changes"]})
                    if m and m.get("valid"):
                        results[c["name"]] = (self.per_task(m), m["scores"]["mean_score"])
                        mets[c["name"]] = self.metrics(c["id"])
                self.update_frontier(results)
                self.update_summary(it, p["candidates"], results, p["propose_seconds"], time.time() - t0, mets)
                print(f"  results: {{{', '.join(f'{k}: {v[1]:.3f}' for k, v in results.items())}}}", flush=True)
            state["done"] = it
            done_iters.write_text(json.dumps(state))

    def final(self):
        a = self.a
        cells = a.test_cells.split(",") if a.test_cells else []
        main = [c for c in cells if c not in N_TEST]
        O.final(argparse.Namespace(run=a.run, n_selection=a.n_selection, n_test=a.n_test, test_cells=",".join(main)))
        best = json.loads((self.root / "chosen.json").read_text())["best"]
        for c in [c for c in cells if c in N_TEST]:
            r = O.evaluate(a.run, best, self.archive.dir / best / "harness" / "harness.py", split="test",
                           n=N_TEST[c], export=False, smoke=False, cells=[c])
            (self.root / "private" / best / f"test_{c.replace(':', '_')}.json").write_text(json.dumps(r, indent=1))
            print("test", best, c, r.get("mean_score", r), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cells", required=True, help="comma-separated development tasks")
    ap.add_argument("--seed", default="textarena_standard")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--n-selection", type=int, default=20)
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--test-cells", default="")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--remote", default=f"mailbox:{Path.home() / 'evo_b_mailbox'}")
    a = ap.parse_args()
    O.REMOTE, O.CELLS = remote.make(a.remote), a.cells.split(",")
    r = Run(a)
    r.final() if a.final else r.loop()


if __name__ == "__main__":
    main()
