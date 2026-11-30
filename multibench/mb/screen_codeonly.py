"""Code-only screen: can a short deterministic program, with no model calls, solve a subtask?

A subtask that a pure-code harness solves is a poor test of a meta-learned harness for a frozen LLM: the
search just ends up writing a solver and the model stops mattering (Mastermind, Minesweeper and ALFWorld
pick-and-place reached 1.0 that way in the last run). This screen measures that directly.

Per session (one game, one or more of its subtasks):
  1. probe     (cluster, CPU)  real episodes on SELECTION instances, two random-player and one expert
                               (the adapter's oracle), written as readable traces. The evaluation uses
                               SEARCH instances, so the proposer never sees an evaluated instance.
  2. propose   (Mac)           one Opus session in the proposer sandbox (sandbox/run_proposer.py) gets
                               the traces, the adapter source and a crash test, and writes
                               harness/harness.py whose `run_episode(env, chat)` never calls `chat`.
                               One session per game, capped in time, no retries except infrastructure
                               crashes.
  3. eval      (cluster, CPU)  that harness on the first N search instances of each subtask, with a
                               `chat` that raises (and is counted), and the random player of
                               mb/verify.py on the same instances. One subprocess per episode with a
                               timeout; resumable.
  4. summary   (Mac)           scores.json per session -> notes/codeonly_screen.md.

The harness sees the env through a proxy that exposes only the public TextEnv interface (instructions,
observation, act, admissible, done, steps, max_steps, reads_full_reply, bench, subtask), and its source
is checked for private-attribute access, network, subprocess and file I/O before it runs.

Environment roles that are an LLM in the suite: 20Q and Guess Who's gamemaster is Jev (an API, as in
mb/screen.py); DC's suspects and clembench's Wordle critic are played by smoke.stub_responder, since the
chat model needs a GPU and this screen runs none. Those two cells are therefore a code-only lower bound.

    python -m mb.screen_codeonly probe   --out RUN            # cluster
    python -m mb.screen_codeonly propose --out ~/evo_b_runs/codeonly_screen [--sessions a,b] [--parallel 2]
    python -m mb.screen_codeonly eval    --out RUN --harnesses DIR [--n 30] [--workers 32]   # cluster
    python -m mb.screen_codeonly summary --out ~/evo_b_runs/codeonly_screen --note notes/codeonly_screen.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SESSIONS = {
    "twx_coin": ["twx_coin:hard"],
    "twx_mapreader": ["twx_mapreader:hard"],
    "twx_twc": ["twx_twc:medium", "twx_twc:hard"],
    "twx_cooking": ["twx_cooking:medium"],
    "twx_arithmetic": ["twx_arithmetic:tales"],
    "twx_sorting": ["twx_sorting:tales"],
    "clemwordle": ["clemwordle:plain", "clemwordle:withclue", "clemwordle_critic:withcritic"],
    "circuit": ["circuit:all"],
    "movierec": ["movierec:all"],
    "guesswho": ["guesswho:all"],
    "guessnumber": ["guessnumber:hard"],
    "mastermind": ["mastermind:hard", "mastermind:extreme"],
    "hangman": ["hangman:hard"],
    "wordle": ["wordle:hard5"],
    "twentyq": ["twentyq:hard-things"],
    "boxinggym": ["boxinggym:hyperbolic/direct", "boxinggym:survival/direct", "boxinggym:location/direct"],
    "alfworld": ["alfworld:look_at_obj_in_light"],
    "sciworld": ["sciworld:boil", "sciworld:chemistry-mix-paint-secondary-color"],
    "babyai": ["babyai:balrog/putnext", "babyai:balrog/pick_up_seq_go_to"],
    "dc": ["dc:all"],
}
JEV_BENCHES = {"twentyq", "guesswho"}
STUB_BENCHES = {"dc", "clemwordle_critic"}
# BoxingGym goals whose metric is an accuracy: classified on raw_score (in [0, 1]); the others are errors
BOXING_ACC = {"hyperbolic/direct", "survival/direct"}
ADAPTER_FILE = {"mastermind": "tagames", "hangman": "tagames", "guessnumber": "tagames", "guesswho": "tagames",
                "circuit": "mtp", "movierec": "mtp", "dc": "arbench", "clemwordle_critic": "clemwordle"}
HARNESS_SECONDS = 600         # in-episode alarm (harness + env), then the episode is scored as it stands
EPISODE_TIMEOUT = 900         # hard kill of the episode subprocess
SESSION_TIMEOUT = 20 * 60     # one Opus session
BUDGET_USD = 40.0             # stop proposing once the logged spend reaches this
FORBIDDEN = [(r"\benv\s*\.\s*_", "private env attribute"),
             (r"__closure__|__dict__|__globals__|\bimport\s+(gc|inspect)\b|getattr\(\s*env\s*,\s*[\"']_|vars\(\s*env",
              "introspection"),
             (r"\b(import|from)\s+(socket|urllib|requests|http|subprocess|multiprocessing|ctypes|pathlib|shutil)\b",
              "network/subprocess/file import"), (r"(?<![\w.])open\(|\bio\.open", "file I/O"),
             (r"\bos\.(system|popen|exec|spawn|remove|listdir|walk)", "os call")]


def _slug(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def _split(cell):
    b, s = cell.split(":", 1)
    return b, s


def _responder(bench):
    if bench in JEV_BENCHES:
        from mb.jev import Jev, responder_for
        return responder_for(bench, Jev())
    if bench in STUB_BENCHES:
        from mb.smoke import stub_responder
        return stub_responder
    return None


# ------------------------------------------------------------------ 1. probes (cluster)
def _probe_md(cell, kind, inst_idx, env, steps, res, cap=30):
    L = [f"# {cell}: probe episode, {kind} player (a selection-split instance, #{inst_idx})", "",
         f"max_steps={env.max_steps}  reads_full_reply={env.reads_full_reply}  bench={env.bench!r}  "
         f"subtask={env.subtask!r}", "", "## env.instructions", "", "```", env.instructions, "```", "",
         "## env.observation before the first action", "", "```", steps[0]["obs_before"], "```", "", "## Steps", ""]
    show = steps if len(steps) <= cap else steps[:cap - 3] + [None] + steps[-3:]
    for i, s in enumerate(show):
        if s is None:
            L += [f"... ({len(steps) - cap + 3} steps omitted) ...", ""]
            continue
        adm = s["admissible"]
        L.append(f"### step {s['n']}")
        if adm is not None:
            a = adm if len(adm) <= 60 else adm[:60] + [f"... (+{len(adm) - 60} more)"]
            L.append(f"env.admissible() ({len(adm)}): {a}")
        L += ["action:", "```", s["action"], "```", "observation:", "```", s["obs"], "```", ""]
    L += [f"## Result: score={res.get('score')} success={res.get('success')} steps={res.get('steps')}"
          + (f" raw_score={res.get('raw_score')}" if "raw_score" in res else ""), ""]
    return "\n".join(L)


def probe(a):
    import random
    from mb.benches import get
    from mb.verify import random_action
    out = Path(a.out) / "probes"
    out.mkdir(parents=True, exist_ok=True)
    for sess, cells in SESSIONS.items():
        if a.sessions and sess not in a.sessions.split(","):
            continue
        for cell in cells:
            bench, sub = _split(cell)
            b = get(bench)
            insts = b.instances(sub, "selection") or b.instances(sub, "search")[-3:]
            for k, kind in enumerate(["random", "random", "expert"]):
                f = out / f"{_slug(cell)}__{k}_{kind}.md"
                if f.exists():
                    continue
                inst = insts[k % len(insts)]
                try:
                    env = b.make(sub, inst, _responder(bench))
                    rng, steps = random.Random(1000 + k), []
                    while not env.done and len(steps) < 400:
                        before = env.observation
                        adm = env.admissible()
                        act = random_action(env, rng) if kind == "random" else env._oracle_next()
                        if act is None:
                            break
                        obs = env.act(act)
                        steps.append({"n": len(steps) + 1, "obs_before": before, "admissible": adm,
                                      "action": act, "obs": obs})
                    if not steps:
                        steps = [{"n": 0, "obs_before": env.observation, "admissible": None, "action": "", "obs": ""}]
                    res = env.result()
                    res.update({k2: getattr(env, k2) for k2 in ("raw_score",) if hasattr(env, k2)})
                    f.write_text(_probe_md(cell, kind, k, env, steps, res))
                    print(f"probe {cell} {kind}: score={res.get('score')} steps={len(steps)}", flush=True)
                except Exception as e:
                    print(f"probe {cell} {kind}: ERROR {e!r}", flush=True)


# ------------------------------------------------------------------ 2. proposer sessions (Mac)
TASK = """# Task: a game harness that never calls the model

Write `harness/harness.py` defining

    def run_episode(env, chat): ...

It plays ONE episode of the game below and returns when `env.done` is true (or when it gives up).
**The language model is disabled for this task:** `chat` raises an exception if called. Every action must
be chosen by your own deterministic Python code (standard library and numpy only). You may embed any data
you know in the file itself (word lists, rules, lookup tables, physical facts, ...), but the harness may not
read or write files, use the network, start processes, or run longer than about 2 minutes per episode.

Goal: the highest mean score you can get on unseen instances of these subtasks (all are played by the
same file; `env.bench` and `env.subtask` tell you which one you are in):

{cells}

## The env object (this is all your harness can use)

- `env.instructions` (str): the game's opening text (rules, task, format).
- `env.observation` (str): the latest observation. Before the first action some games leave it empty and put
  the opening observation at the end of `env.instructions` (the probes show which).
- `env.act(action: str) -> str`: take one action, returns the next observation. Calling it after the
  episode ended raises an exception.
- `env.done` (bool), `env.steps` (int), `env.max_steps` (int; the episode ends when steps reach it).
- `env.admissible()`: list of valid action strings right now where the game provides them, else None.
- `env.reads_full_reply` (bool): True when the game's parser searches the whole action text for its
  format (e.g. `[guess]`, `<answer>..</answer>`); your action string can then be just that format.
- `env.bench`, `env.subtask` (str).
Anything else (in particular attributes starting with `_`) is not reachable from the harness, and a source
check rejects access to private attributes, introspection, `open(`, network or subprocess imports.

## Files here

- `probes/`: real episodes of each subtask on other instances (two by a random player, one by an expert
  player where the game has one): the exact instruction text, observations, admissible actions, actions
  that the game accepted or rejected, and the final score. Read them first; they define the formats.
- `adapters/`: the source of the adapter that wraps this game for the suite (for reference: action
  parsing, scoring, step budget). The underlying game libraries are not installed here.
- `mock_env.py`: crash test, `python mock_env.py` runs `harness/harness.py` on a stand-in game.

## How to work

Keep it short: you have about 15 minutes. Read the probes, decide on a strategy, write the harness. Where
practical, write a small simulator of the game from the rules (in a separate file, e.g. `sim.py`; it is not
part of the submission) and test the harness against it. Make the harness robust: parse observations
defensively, never crash (catch exceptions and fall back to a valid action), and never loop forever.
Finish with `harness/harness.py` saved, `python mock_env.py` passing, and a three-line `NOTES.md`
describing the strategy and how well you expect it to do.
"""

MOCK = '''"""Crash test: runs harness/harness.py on a stand-in game whose `chat` raises, like the real evaluation."""
import importlib.util, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))


class MockEnv:
    def __init__(self, steps=6):
        self.instructions = "[MOCK] Stand-in game. Any action is accepted. You have %d turns." % steps
        self.observation = "[MOCK] Make your first move."
        self.max_steps, self.steps, self.done = steps, 0, False
        self.reads_full_reply, self.bench, self.subtask = False, "mock", "mock"

    def admissible(self):
        return ["look", "wait"]

    def act(self, action):
        if self.done:
            raise RuntimeError("episode over")
        self.steps += 1
        self.done = self.steps >= self.max_steps
        self.observation = "[MOCK] You did %r. Nothing happens." % str(action)[:80]
        return self.observation


def chat(*a, **k):
    raise RuntimeError("the model is disabled")


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("h", os.path.join(HERE, "harness", "harness.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    e = MockEnv(); m.run_episode(e, chat)
    print("ok: %d actions, done=%s" % (e.steps, e.done))
'''


def session_cost(log: Path):
    """(total_cost_usd, duration_min, turns) of the session's result line; list-price equivalent."""
    cost = dur = turns = None
    if log.exists():
        for line in log.read_text(errors="ignore").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("type") == "result":
                cost, dur, turns = e.get("total_cost_usd"), round((e.get("duration_ms") or 0) / 60000, 1), e.get("num_turns")
    return cost, dur, turns


def build_ws(sess, root: Path, probes: Path):
    ws = root / sess / "workspace"
    shutil.rmtree(ws, ignore_errors=True)
    (ws / "harness").mkdir(parents=True)
    (ws / "probes").mkdir()
    (ws / "adapters").mkdir()
    cells = SESSIONS[sess]
    for c in cells:
        for f in sorted(probes.glob(f"{_slug(c)}__*.md")):
            shutil.copy(f, ws / "probes" / f.name)
        bench = _split(c)[0]
        src = ADAPTER_FILE.get(bench, "twx" if bench.startswith("twx_") else bench)
        shutil.copy(Path(__file__).parent / "benches" / f"{src}.py", ws / "adapters" / f"{src}.py")
    if not any((ws / "probes").iterdir()):
        raise RuntimeError(f"{sess}: no probes in {probes}")
    shutil.copy(Path(__file__).parent / "core.py", ws / "adapters" / "core.py")
    (ws / "TASK.md").write_text(TASK.format(cells="\n".join(f"- bench `{_split(c)[0]}`, subtask `{_split(c)[1]}`"
                                                             for c in cells)))
    (ws / "mock_env.py").write_text(MOCK)
    (ws / "harness" / "harness.py").write_text("def run_episode(env, chat):\n    raise NotImplementedError\n")
    return ws


def spent(root: Path):
    tot = 0.0
    for f in root.glob("*/cost.json"):
        tot += json.loads(f.read_text()).get("usd_list_equiv") or 0
    return tot


def propose_one(sess, root: Path, probes: Path):
    d = root / sess
    if (d / "cost.json").exists():
        return sess, json.loads((d / "cost.json").read_text())
    ws = build_ws(sess, root, probes)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sandbox"))
    import run_proposer
    log = d / "proposer.jsonl"
    t0 = time.time()
    rc = run_proposer.run(ws, log, model="claude-opus-5-5", timeout=SESSION_TIMEOUT)
    cost, dur, turns = session_cost(log)
    h = ws / "harness" / "harness.py"
    if h.exists():
        shutil.copy(h, d / "harness.py")
    if (ws / "NOTES.md").exists():
        shutil.copy(ws / "NOTES.md", d / "NOTES.md")
    rec = {"session": sess, "cells": SESSIONS[sess], "rc": rc, "usd_list_equiv": cost, "minutes": dur,
           "wall_minutes": round((time.time() - t0) / 60, 1), "turns": turns,
           "timed_out": rc is None, "model": "claude-opus-5-5",
           "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (d / "cost.json").write_text(json.dumps(rec, indent=1))
    return sess, rec


def propose(a):
    root = Path(a.out).expanduser()
    probes = root / "probes"
    todo = [s for s in SESSIONS if not a.sessions or s in a.sessions.split(",")]
    with ThreadPoolExecutor(a.parallel) as ex:
        futs = {}
        for s in todo:
            futs[ex.submit(_guarded, s, root, probes)] = s
        for f in as_completed(futs):
            s, rec = f.result()
            print(f"{s}: {rec}  total so far ${spent(root):.2f}", flush=True)


def _guarded(sess, root, probes):
    if spent(root) >= BUDGET_USD and not (root / sess / "cost.json").exists():
        return sess, {"skipped": f"budget ${BUDGET_USD} reached"}
    return propose_one(sess, root, probes)


# ------------------------------------------------------------------ 3. evaluation (cluster)
class ModelDisabled(Exception):
    pass


class PublicEnv:
    """The public TextEnv interface only."""
    def __init__(self, env):
        self.act = env.act
        self.admissible = env.admissible
        self.instructions = env.instructions
        self.max_steps = env.max_steps
        self.reads_full_reply = env.reads_full_reply
        self.bench, self.subtask = env.bench, env.subtask
        self._get = lambda k: getattr(env, k)

    observation = property(lambda s: s._get("observation"))
    done = property(lambda s: s._get("done"))
    steps = property(lambda s: s._get("steps"))


def source_problems(src):
    return sorted({why for rx, why in FORBIDDEN if re.search(rx, src)})


def _ep_path(run, sess, mode, cell, inst):
    return Path(run) / sess / mode / _slug(cell) / (_slug(str(inst)) + ".json")


def _episode(job):
    run, sess, mode, cell, inst, hpath = job
    import random
    from mb.benches import get
    bench, sub = _split(cell)
    t0 = time.time()
    calls = [0]
    env = None
    rec = {}
    try:
        env = get(bench).make(sub, inst, _responder(bench))
        if mode == "random":
            from mb.verify import play
            play(env, random.Random(int.from_bytes(env.instance_id.encode()[:4], "little")))
        else:
            import importlib.util
            spec = importlib.util.spec_from_file_location("codeonly_harness", hpath)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            def chat(*a_, **k_):
                calls[0] += 1
                raise ModelDisabled("the model is disabled in the code-only screen")

            def alarm(*_):
                raise TimeoutError(f"harness exceeded {HARNESS_SECONDS}s")
            signal.signal(signal.SIGALRM, alarm)
            signal.alarm(HARNESS_SECONDS)
            try:
                mod.run_episode(PublicEnv(env), chat)
            except Exception as e:      # the episode is scored as it stands; the exception is kept
                rec["harness_exception"] = repr(e)[:300]
            finally:
                signal.alarm(0)
        rec.update(env.result())
        if hasattr(env, "raw_score"):
            rec["raw_score"] = env.raw_score
    except Exception as e:
        rec = {"bench": bench, "subtask": sub, "instance": inst, "score": float("nan"), "success": None,
               "error": "setup/run: " + repr(e)[:300]}
    rec.update(mode=mode, model_calls=calls[0], seconds=round(time.time() - t0, 1))
    p = _ep_path(run, sess, mode, cell, inst)
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(str(p) + ".tmp", "w"), default=str)
    os.replace(str(p) + ".tmp", p)


def _episode_subprocess(job):
    run, sess, mode, cell, inst, _ = job
    cmd = [sys.executable, "-m", "mb.screen_codeonly", "one", "--job", json.dumps(job)]
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=EPISODE_TIMEOUT)
        if cp.returncode == 0:
            return job, None
        err = f"exit {cp.returncode}: {cp.stderr.strip()[-300:]}"
    except subprocess.TimeoutExpired:
        err = f"killed after {EPISODE_TIMEOUT}s"
    p = _ep_path(run, sess, mode, cell, inst)
    p.parent.mkdir(parents=True, exist_ok=True)
    # a harness that hangs past the hard limit scores 0 (its fault); a crash outside the harness is an error
    json.dump({"score": 0.0 if mode == "code" else float("nan"), "success": False, "error": err,
               "harness_fault": mode == "code" and "killed" in err, "mode": mode}, open(p, "w"))
    return job, err


def evaluate(a):
    from mb.benches import get
    hdir = Path(a.harnesses)
    jobs = []
    for sess, cells in SESSIONS.items():
        if a.sessions and sess not in a.sessions.split(","):
            continue
        h = hdir / sess / "harness.py"
        modes = ["random"] + (["code"] if h.exists() else [])
        if h.exists():
            probs = source_problems(h.read_text())
            (Path(a.out) / sess).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / sess / "source_check.json").write_text(json.dumps(probs))
            if probs:
                print(f"{sess}: harness source check failed {probs}; code mode not run", flush=True)
                modes = ["random"]
        for cell in cells:
            bench, sub = _split(cell)
            for inst in get(bench).instances(sub, "search", limit=a.n):
                for mode in modes:
                    p = _ep_path(a.out, sess, mode, cell, inst)
                    if p.exists() and not json.load(open(p)).get("error"):
                        continue
                    jobs.append((a.out, sess, mode, cell, inst, str(h)))
    print(f"{len(jobs)} episodes to run", flush=True)
    jobs.sort(key=lambda j: hash((j[4], j[3], j[2])) % 1000)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for k, f in enumerate(as_completed([ex.submit(_episode_subprocess, j) for j in jobs]), 1):
            job, err = f.result()
            if err or k % 50 == 0:
                print(f"[{k}/{len(jobs)} {time.time() - t0:.0f}s] {job[1]} {job[2]} {job[3]} {err or ''}"[:250], flush=True)
    merge(a)


def _stats(eps, sub):
    ok = [e for e in eps if not e.get("error") or e.get("harness_fault")]
    key = "raw_score" if sub in BOXING_ACC else "score"
    sc = [float(e[key]) for e in ok if isinstance(e.get(key), (int, float)) and not math.isnan(float(e[key]))]
    wins = [e["success"] for e in ok if e.get("success") is not None]
    return {"n": len(eps), "scored": len(sc), "errors": sum(bool(e.get("error")) for e in eps),
            "metric": key, "mean": round(sum(sc) / len(sc), 4) if sc else None,
            "success_rate": round(sum(map(bool, wins)) / len(wins), 4) if wins else None,
            "higher_is_better": next((e.get("higher_is_better") for e in ok if "higher_is_better" in e), True),
            "model_calls": sum(e.get("model_calls", 0) for e in eps),
            "harness_exceptions": sum(bool(e.get("harness_exception")) for e in eps),
            "mean_steps": round(sum(e.get("steps", 0) for e in ok) / len(ok), 1) if ok else None}


def merge(a):
    from mb.benches import get
    for sess, cells in SESSIONS.items():
        if a.sessions and sess not in a.sessions.split(","):
            continue
        out = {}
        for cell in cells:
            bench, sub = _split(cell)
            insts = get(bench).instances(sub, "search", limit=a.n)
            out[cell] = {}
            for mode in ("code", "random"):
                eps = [json.load(open(p)) for i in insts if (p := _ep_path(a.out, sess, mode, cell, i)).exists()]
                if eps:
                    out[cell][mode] = _stats(eps, sub)
        d = Path(a.out) / sess
        d.mkdir(parents=True, exist_ok=True)
        (d / "scores.json").write_text(json.dumps(out, indent=1))
        print(sess, json.dumps({c: {m: v.get("mean") for m, v in r.items()} for c, r in out.items()}), flush=True)


# ------------------------------------------------------------------ 4. summary (Mac)
def classify(x, hib=True):
    if x is None:
        return "n/a"
    if not hib:
        return "see note"
    return "code-solvable" if x >= 0.8 else "partly" if x >= 0.3 else "needs the model"


def summary(a):
    root = Path(a.out).expanduser()
    rows, total = [], 0.0
    for sess, cells in SESSIONS.items():
        c = json.loads((root / sess / "cost.json").read_text()) if (root / sess / "cost.json").exists() else {}
        s = json.loads((root / sess / "scores.json").read_text()) if (root / sess / "scores.json").exists() else {}
        total += c.get("usd_list_equiv") or 0
        for i, cell in enumerate(cells):
            r = s.get(cell, {})
            code, rnd = r.get("code", {}), r.get("random", {})
            rows.append((cell, code.get("mean"), code.get("success_rate"), rnd.get("mean"), code.get("n"),
                         code.get("metric", ""), classify(code.get("mean"), code.get("higher_is_better", True)),
                         (f"{c['usd_list_equiv']:.2f}" if c.get("usd_list_equiv") is not None else "-") if i == 0
                         else "(shared)", c.get("minutes")))
    L = ["| subtask | code-only | success | random | n | metric | class | session USD | min |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| " + " | ".join("-" if v is None else str(v) for v in r) + " |")
    L.append(f"\nTotal Opus spend (list-price equivalent from the session result lines): ${total:.2f}")
    print("\n".join(L))
    return L, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "propose", "eval", "merge", "summary", "one"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--sessions", default=None)
    ap.add_argument("--harnesses", default=None)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--job", default=None)
    a = ap.parse_args()
    if a.cmd == "one":
        _episode(tuple(json.loads(a.job)))
    elif a.cmd == "probe":
        probe(a)
    elif a.cmd == "propose":
        propose(a)
    elif a.cmd == "eval":
        evaluate(a)
    elif a.cmd == "merge":
        merge(a)
    else:
        summary(a)


if __name__ == "__main__":
    main()
