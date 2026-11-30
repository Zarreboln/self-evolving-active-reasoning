"""Replay groups whose version was rejected, with the fallback version the current rule would use.

Under the old rule a group whose new version was rejected by the check scored 0. The current rule
(deploy3, SIMPLE) plays that group with the previous accepted version instead. This script plays the
same problems of each such group with that version and writes the scores to a separate key, so the
original records stay untouched. It calls no proposer: only the frozen policy plays.

    python -m mb.evolve.replay_fallback --run mz2_test_r0 --task T5 --fallback v0
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mb.evolve import remote

RUNS = Path.home() / "evo_b_runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--task", required=True, help="test task id, e.g. T5")
    ap.add_argument("--fallback", default="v0", help="last version that passed the check")
    ap.add_argument("--remote", default=f"mailbox:{Path.home() / 'evo_b_mailbox'}")
    a = ap.parse_args()
    box = remote.make(a.remote)
    plays = [json.loads(l) for l in (RUNS / a.run / "private" / "plays.jsonl").read_text().splitlines()]
    mine = {p["tag"]: p for p in plays if p["tag"].startswith(a.task + "_")}
    fb = next(p for t, p in mine.items() if t.endswith("_" + a.fallback) or t == f"{a.task}_g1_{a.fallback}")
    harness = box.repo / "play_requests" / fb["key"] / "harness.py"
    todo = []
    for tag, p in sorted(mine.items()):
        if not tag.split("_")[1].startswith("g"):
            continue
        res = box.repo / "play_results" / p["key"] / "private.json"
        if res.exists() and "rejected" in json.loads(res.read_text()):
            g = tag.split("_")[1]
            key = f"{a.run}_fallback/{a.task}_{g}_{a.fallback}/{p['cell'].replace(':', '_')}"
            todo.append((g, key, p))
    print("replaying", [g for g, _, _ in todo], "with", a.fallback, flush=True)

    def one(item):
        g, key, p = item
        remote.play(box, key, str(harness), p["cell"], "test", p["instances"], visible_only=True)
        res = json.loads((box.repo / "play_results" / key / "private.json").read_text())
        bench, sub = p["cell"].split(":", 1)
        eps = res.get("per_episode") or {}
        sc = [eps.get(hashlib.md5(f"{bench}/{sub}/{i}".encode()).hexdigest()[:10], {}).get("score")
              for i in p["instances"]]
        sc = [s for s in sc if isinstance(s, (int, float))]
        return g, {"key": key, "rejected_play": p["key"], "problems": len(p["instances"]), "scored": len(sc),
                   "mean": round(sum(sc) / len(sc), 4) if sc else None}

    with ThreadPoolExecutor(max(1, len(todo))) as ex:
        out = dict(ex.map(one, todo))
    dest = RUNS / a.run / f"fallback_{a.task}.json"
    dest.write_text(json.dumps({"fallback": a.fallback, "groups": out}, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
