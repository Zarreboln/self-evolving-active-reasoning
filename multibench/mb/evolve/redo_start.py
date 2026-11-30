"""Redo the start (compose + group 1) of development tasks whose compose session failed in one round.

In mz2 round 4 two compose sessions failed for reasons outside the method (a container-name clash and
an API content filter), so those tasks started from the plain agent. This reruns, for those tasks only,
what the round should have done: compose from the same theta (leave one out) and play group 1 on the
same problems. It stops before the first edit. Results go to a separate run folder; the original round
is untouched.

    python -m mb.evolve.redo_start --src mz2 --round 4 --tasks hangman:basic,wordle:basic7
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from mb.evolve import meta_learn as M
from mb.evolve import meta_learn0 as L
from mb.evolve import deploy3 as D


COPY_NOTE = """

## Infrastructure note (not part of the learned playbook)

Copy large data, such as an embedded word list, with shell commands (cp, or a short Python script that
reads one file and writes another). Never write long verbatim lists out in your own reply or in a file
you type: very long verbatim output can be blocked by the API and end the session with nothing built.
"""


import re
PROFANITY = re.compile(r"\b(cunts?|fuck\w*|shit\w*|nigg(?:er|a)s?|faggots?|bitch(?:es)?|whores?|sluts?|pussy|pussies)\b", re.I)


def strip_reasoning(text):
    """Keep each action's final line and the game's own messages; drop model-call sections and the
    executor's reasoning (in the action block and echoed as [Player] lines in observations)."""
    out, sec, in_block, block = [], "", False, []
    for line in text.splitlines():
        if line.startswith("## "):
            sec = line
            if not sec.startswith("## model call"):
                out.append(line)
            continue
        if sec.startswith("## model call"):
            continue
        if line.startswith("```"):
            if not in_block:
                in_block, block = True, []
            else:
                in_block = False
                if sec.startswith("## action") and not any(o == "**observation:**" for o in out[-3:]):
                    last = [b for b in block if b.strip()]
                    block = last[-1:] if last else []
                else:
                    kept, skip = [], False
                    for b in block:
                        if b.startswith("[Player]"):
                            skip = True
                            continue
                        if b.startswith("[GAME]"):
                            skip = False
                        if not skip:
                            kept.append(b)
                    block = kept
                out.extend(["```"] + block + ["```"])
            continue
        if in_block:
            block.append(line)
        else:
            out.append(line)
    return "\n".join(out) + "\n"


class StopBeforeEdit(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--remote", default=f"mailbox:{Path.home() / 'evo_b_mailbox'}")
    ap.add_argument("--copy-note", action="store_true",
                    help="add an infrastructure note to the compose prompt: copy large data with shell commands "
                         "instead of writing it out (works around the API output filter on long verbatim lists)")
    ap.add_argument("--mask-profanity", action="store_true",
                    help="mask profanity in the traces shown to the proposer (a word the executor itself wrote "
                         "in its reasoning tripped the API output filter)")
    ap.add_argument("--withhold-profane", action="store_true",
                    help="replace a whole probe trace that contains profanity by a one-line note (masking alone "
                         "still let the proposer reconstruct the word and trip the filter)")
    ap.add_argument("--strip-reasoning", action="store_true",
                    help="in traces shown to the proposer keep only actions and game feedback: drop the executor's "
                         "reasoning (long word enumerations in it tripped the API output filter)")
    ap.add_argument("--theta", default="", help="theta folder to start from (default: r<round-1>)")
    a = ap.parse_args()
    a.run = f"{a.src}_r{a.round}start" + ("_copynote" if a.copy_note else "") + (f"_{a.theta}" if a.theta else "") + ("_mask" if a.mask_profanity else "") + ("_withhold" if a.withhold_profane else "") + ("_strip" if a.strip_reasoning else "")
    L.setup(a)
    D.GROUPS = L.GROUPS
    g, meta, books = M.load_theta(L.RUNS / a.src / "theta" / (a.theta or f"r{a.round - 1}"))
    L.with_docs(books)
    if a.copy_note:
        L.S.TASK_COMPOSE += COPY_NOTE
    L.S.NO_TRANSFER = not (g["nodes"] or g["leaves"])
    rdir = L.RUNS / a.run / f"round{a.round}"
    inner = L.Inner0(a, rdir, g)

    if a.mask_profanity or a.withhold_profane or a.strip_reasoning:
        orig_play = inner.play

        def play(tag, code, items):
            dest = orig_play(tag, code, items)
            for tr in Path(dest).glob("*/trace.md"):
                t = tr.read_text()
                if a.strip_reasoning:
                    t = strip_reasoning(t)
                    tr.write_text(t)
                if a.withhold_profane and PROFANITY.search(t):
                    tr.write_text("(This episode's trace is withheld: it contained text that the API output filter "
                                  "blocks.)\n")
                    continue
                m = PROFANITY.sub(lambda x: x.group(0)[0] + "*" * (len(x.group(0)) - 1), t)
                if m != t:
                    tr.write_text(m)
            return dest
        inner.play = play

    def stop(*_args, **_kw):
        raise StopBeforeEdit
    inner.test_edit = stop                       # group 1 only: no edits

    out = {}
    for k, t in enumerate(inner.tasks, 1):
        try:
            inner.run_task(k, t, M.leave_one_out(inner.g0, t), json.loads(json.dumps(L.EMPTY_META)))
        except StopBeforeEdit:
            pass
        used = inner.done(f"T{k}_compose_used") or {}
        plays = [json.loads(l) for l in (rdir / "private" / "plays.jsonl").read_text().splitlines()]
        p = next(x for x in plays if x["tag"].startswith(f"T{k}_g1_"))
        res = json.loads((inner.box.repo / "play_results" / p["key"] / "private.json").read_text())
        bench, sub = p["cell"].split(":", 1)
        eps = res.get("per_episode") or {}
        sc = [eps.get(hashlib.md5(f"{bench}/{sub}/{i}".encode()).hexdigest()[:10], {}).get("score")
              for i in p["instances"]]
        sc = [0.0 if "rejected" in res else s for s in sc if isinstance(s, (int, float)) or "rejected" in res]
        out[t] = {"compose": used.get("outcome"), "g1_key": p["key"], "g1_problems": len(p["instances"]),
                  "g1_mean": round(sum(sc) / len(sc), 4) if sc else None}
        print(t, out[t], flush=True)
    (L.RUNS / a.run / "g1_scores.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
