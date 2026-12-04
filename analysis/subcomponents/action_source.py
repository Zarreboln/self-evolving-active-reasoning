"""Share of actions preceded by at least one model call, in the start harness (group 1, v0) of each new
task, for the empty theta (mz2_test_r0) and the learned theta (mz2_test_r4). Read from exported traces:
'## model call (before action k)' blocks precede the action they fed."""
import re, json
from pathlib import Path
R = Path.home()/"evo_b_runs"
TASKS = {"T1":"Mastermind","T2":"ALFWorld pick & place","T3":"20 Questions","T4":"Minesweeper",
         "T5":"Wordle hard 5","T6":"Hangman hard","T7":"SciWorld grow plant"}
out = {}
for T,name in TASKS.items():
    row = {}
    for run in ["r0","r4"]:
        A=M=C=E=0
        for tr in sorted((R/f"mz2_test_{run}/exports/{T}_g1_v0/episodes").glob("*/trace.md")):
            s = tr.read_text(); E += 1
            acts = len(re.findall(r"^## action \d+", s, re.M))
            calls = re.findall(r"^## model call \(before action (\d+)\)", s, re.M)
            A += acts; C += len(calls); M += len(set(calls))
        row[run] = {"episodes":E,"actions":A,"model_calls":C,"actions_with_model":M,
                    "share_model":round(M/A,3) if A else None,"calls_per_action":round(C/A,2) if A else None}
    out[name] = row
    f = lambda r: f"{row[r]['share_model']:.0%} of {row[r]['actions']} actions ({row[r]['calls_per_action']} calls/action, {row[r]['episodes']} ep)"
    print(f"{name:24s} empty θ: {f('r0'):45s} learned θ: {f('r4')}")
json.dump(out, open("action_source.json","w"), indent=1)
