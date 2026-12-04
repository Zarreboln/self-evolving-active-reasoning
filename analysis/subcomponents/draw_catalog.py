"""Catalogue of theta sub-components: what each does, its main functions, its size, and which new tasks reused it."""
from slide_names import to_slide_names
import json
from pathlib import Path
exec(open("subcomp_reuse.py").read().split("res = {}")[0])          # SRC, SUB, OVR, NAME2SUB, units, words
_d=open("draw_subcomp.py").read()
exec(_d[:_d.index("AS=json")])                       # imports, R, WS, TID
exec(_d[_d.index("LETTER=["):_d.index("GROUPS=")])    # LETTER, WORLD, DCS
exec(_d[_d.index("def declared"):_d.index("S2A=")])  # declared()
OVR.update({("BabyAI Open leaf","describe"):"observation / goal parser",("DC leaf","BYSTANDER_MARKS"):"evidence and verdict",("DC leaf","CONFESS_RE"):"evidence and verdict"})
PRIMARY={"loop skeleton":["code_driven_loop"],"model-call helpers":["model_calls"],
         **{s:["letter_feedback_solver"] for s in LETTER},
         **{s:["grid_nav_controller","SciWorld leaf"] for s in WORLD},**{s:["DC leaf"] for s in DCS}}
size={}
d=WS/"T1_compose"
for s,srcs in PRIMARY.items():
    n=0
    for src in srcs:
        for name,code in units((d/SRC[src]).read_text()).items():
            if (OVR.get((src,name)) or NAME2SUB.get(name))==s: n+=len(code.splitlines())
    size[s]=n
CARDS=[("code_driven_loop","#0F7F73","the skeleton every harness follows",[
  ("loop skeleton","Parse the rules once; read only the game's own text into memory; code decides; the model fills one narrow role that code checks; a valid fallback; the exact action format.",
   "parse_rules · update · decide · model_role · last_resort · format_action","Minesweeper: decide = an exact mine-probability solver")]),
 ("model_calls","#4C78A8","how code calls the small model",[
  ("model-call helpers","Cap calls per action and reply length, turn errors into empty replies; clean replies; ask several times and keep only items code accepts; majority vote over explicit answers.",
   "make_budget · call · extract_action · propose_checked · vote · classify","20 Questions: candidates weighted by how many calls proposed them")]),
 ("letter_feedback_solver (+ Wordle, Hangman leaves)","#C7820A","hidden-word games with per-letter feedback",[
  ("vocabulary","Embedded English word lists by length, common words first with prior weights; missing lengths are seeded.","load_vocab · seed_vocab","Wordle hard: the 5-letter list"),
  ("feedback parser","Read word length, guess budget, every (guess, feedback) pair and the rejected words from the game text.","read_rules · parse_feedback · rejected_words","'CRANE: G Y X X G' → (crane, GYXXG)"),
  ("candidate filter","Keep only words that would have produced every feedback seen; per-position allowed letters and letter counts.","score_pattern · consistent · constraints","thousands of words → a few"),
  ("guess chooser","Pick the guess that best splits the remaining candidates, weighted by how common they are; a frequent-letter opener.","best_guess · wsplit · opener · safe_probe","Hangman: the letter covering most candidates"),
  ("word proposer (model)","When no listed word fits: a letter model generates strings, the model proposes words, several calls vote on which are real.","letter_model · generate · propose · verify","rare answers outside the word list")]),
 ("grid_nav_controller + SciWorld leaf","#9C755F","text worlds with rooms and objects",[
  ("observation / goal parser","Turn the text view into objects with positions, and the goal sentence into ordered sub-goals; in SciWorld, the task line into target, boxes and room.","parse_obs · parse_goals · parse_task","'open the red door, then go to the key'"),
  ("map and exploration","Build a map from what was seen (dead reckoning on the grid; rooms, doors, closed containers in SciWorld); learn which command form the game accepts.","World · Game · doors_of · closed_containers","Grow plant: walk room to room to find the seeds"),
  ("planner / procedure","Plan the steps to the goal: paths over the map; in SciWorld the experiment: carry the object to the circuit, read the bulb, put it in the matching box.","Planner · plan · bulb_state · material_label","conductivity: bulb on → conductive box")]),
 ("DC leaf","#8E6BB8","interrogate suspects, name the murderer",[
  ("question bank","Fixed opening questions per suspect (alibi, relationship, weapon, who can confirm), then one model-written follow-up that may quote only that suspect.","bank · next_bank_question · follow_up · check_question","'Did you handle the knife?'"),
  ("evidence and verdict","Code counts confessions and flags a planted bystander or a rambling persona; a vote over a fact sheet decides the rest; a late vote cannot move to a flat denier.","confessions · bystanders · vote_notes · final_answer","'I struck him' decides in code")])]
AB={"Wordle hard 5":"WH","Hangman hard":"HH","Mastermind":"MM","Minesweeper":"MS","20 Questions":"20Q","ALFWorld pick & place":"ALF","SciWorld grow plant":"GP"}
def reuse(s):
    out=[]
    for task,ab in AB.items():
        v=R[task]["share_of_subcomponent_reused"].get(s,0)
        if v>=0.5: out.append((ab,"copied"))
        elif v>=0.15: out.append((ab,"partly"))
        elif s in declared(task): out.append((ab,"listed"))
    return out
INK="#1F2633"; GR="#5B6474"
import textwrap
o=[]
def t(x,y,s,fs=18,w=600,c=INK,a="start",fam=None,st=""):
    s=s.replace("&","&amp;").replace("<","&lt;"); f=f' font-family="{fam}"' if fam else ""
    o.append(f'<text x="{x}" y="{y}" font-size="{fs}" font-weight="{w}" fill="{c}" text-anchor="{a}"{f} {st}>{s}</text>')
CW=410; CH=268; GAP=20; GG=40; LX=40; y=118
t(LX,52,"What each θ sub-component does, and which new tasks reused it",28,700)
t(LX,84,"Grouped by the θ component it comes from; lines = code size of this part in θ. Chips = new tasks that copied it (filled), partly copied it (light), or listed it without copying (outline).",17,500,GR)
G={c[0]:c for c in CARDS}
ROWS=[["code_driven_loop","model_calls","DC leaf"],["letter_feedback_solver (+ Wordle, Hangman leaves)"],["grid_nav_controller + SciWorld leaf"]]
maxw=0
for row in ROWS:
    x0=LX
    for comp in row:
        _,col,tag,cards=G[comp]; bw=len(cards)*(CW+GAP)-GAP+28; bh=CH+66
        o.append(f'<rect x="{x0-14}" y="{y}" width="{bw}" height="{bh}" rx="16" fill="{col}" fill-opacity="0.06" stroke="{col}" stroke-opacity="0.35" stroke-width="1.6"/>')
        t(x0+4,y+32,comp,20,700,col); t(x0+4,y+54,tag,15,600,GR)
        for i,(name,desc,fns,ex) in enumerate(cards):
            x=x0+i*(CW+GAP); cy=y+66
            o.append(f'<rect x="{x}" y="{cy}" width="{CW}" height="{CH-14}" rx="12" fill="#FFFFFF" stroke="{col}" stroke-width="2"/>')
            t(x+16,cy+30,name,19,700,INK); t(x+CW-16,cy+30,f"{size[name]} lines",14,600,GR,"end")
            L=textwrap.wrap(desc,50)
            for k,line in enumerate(L): t(x+16,cy+56+k*20,line,15,500,INK)
            yy=cy+56+len(L)*20+2
            F=textwrap.wrap(fns,46)
            for k,line in enumerate(F): t(x+16,yy+k*18,line,13,600,col,fam="Menlo, monospace")
            yy+=len(F)*18+4
            for k,line in enumerate(textwrap.wrap("e.g. "+ex,56)): t(x+16,yy+2+k*18,line,13.5,500,GR,st='font-style="italic"')
            cx=x+16; by=cy+CH-42
            rr=reuse(name)
            for ab,kind in rr:
                w=len(ab)*10+18
                fill={"copied":col,"partly":col,"listed":"#FFFFFF"}[kind]; op={"copied":0.9,"partly":0.3,"listed":1}[kind]
                dash='stroke-dasharray="4 3"' if kind=="listed" else ""
                o.append(f'<rect x="{cx}" y="{by-16}" width="{w}" height="24" rx="12" fill="{fill}" fill-opacity="{op}" stroke="{col}" stroke-width="1.6" {dash}/>')
                t(cx+w/2,by+1,ab,13.5,700,"#FFFFFF" if kind=="copied" else INK,"middle"); cx+=w+6
            if not rr: t(cx,by+1,"no new task",14,600,GR)
        x0+=bw+GG-14
    maxw=max(maxw,x0); y+=CH+66+24
t(LX,y+6,"WH Wordle hard 5 · HH Hangman hard · MM Mastermind · MS Minesweeper · 20Q 20 Questions · ALF ALFWorld pick & place · GP SciWorld grow plant.  Copied ≥ 50% of its code lines, partly 15–50%, listed = compose named it as a source, < 15% copied.",14.5,500,GR)
W=max(maxw,LX+5*(CW+GAP))+10; H=y+30
open("component_catalog.svg","w").write(to_slide_names(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica Neue, Helvetica, Arial, sans-serif"><rect width="{W}" height="{H}" fill="#FFFFFF"/>'+"".join(o)+'</svg>'))
print(size)
