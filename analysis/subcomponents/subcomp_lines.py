"""Line-level version: a sub-component counts as reused in a new task's start harness by the share of its
distinct non-trivial code lines (normalised, >= 20 chars, comments and word lists excluded) that appear in that harness.
Word-list constants are measured separately by the share of their words present in the harness."""
import ast, re, json
from pathlib import Path
exec(open("subcomp_reuse.py").read().split("res = {}")[0])   # reuse SRC, SUB, OVR, PARENT, units, words
OVR.update({("BabyAI Open leaf","describe"):"observation / goal parser",("DC leaf","BYSTANDER_MARKS"):"evidence and verdict",("DC leaf","CONFESS_RE"):"evidence and verdict"})
def L(s): return {re.sub(r"\s+"," ",l).strip() for l in s.splitlines()
                  if len(l.strip())>=20 and not l.strip().startswith(("#",'"""',"'''"))
                  and not re.fullmatch(r"[a-z ,'\"]+", l.strip())}
out = {}
for T,tname in TASKS.items():
    d = WS/f"{T}_compose"; htxt = (d/"harness.py").read_text(); HL = L(htxt); HW = words(htxt)
    from collections import defaultdict
    sl = defaultdict(set); sw = defaultdict(set)          # (sub, src) -> lines / words
    for src,rel in SRC.items():
        for name,code in units((d/rel).read_text()).items():
            sub = OVR.get((src,name)) or NAME2SUB.get(name)
            if name.isupper() or name.endswith("_TEXT"): sw[(sub,src)] |= words(code)
            else: sl[(sub,src)] |= L(code)
    row = {}; best_src = {}
    for s in SUB:
        cands = [(len(w & HW)/len(w), src) for (ss,src),w in sw.items() if ss==s and len(w)>50] if s=="vocabulary" \
           else [(len(a & HL)/len(a), src) for (ss,src),a in sl.items() if ss==s and len(a)>=5]
        v,src = max(cands, default=(0,None)); row[s]=v; best_src[s]=src
    harness_from = len(HL & set().union(*sl.values()))/max(1,len(HL))
    out[tname] = {"share_of_subcomponent_reused":row,"from_source":best_src,"share_of_harness_lines_from_theta":harness_from,"harness_lines":len(HL)}
    print(f"{T} {tname:24s} harness lines from θ: {harness_from:.0%}  ", "  ".join(f"{s[:14]}={v:.0%}({best_src[s]})" for s,v in row.items() if v>=0.05))
json.dump(out, open("subcomp_lines.json","w"), indent=1)
