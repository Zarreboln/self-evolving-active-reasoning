import json
from pathlib import Path
R=json.load(open("subcomp_lines.json"))
WS=Path.home()/"evo_b_runs/mz2_test_r4/workspaces"
TID={"Mastermind":"T1","ALFWorld pick & place":"T2","20 Questions":"T3","Minesweeper":"T4","Wordle hard 5":"T5","Hangman hard":"T6","SciWorld grow plant":"T7"}
SCORE={"Wordle hard 5":0.82,"Hangman hard":0.80,"Mastermind":1.00,"Minesweeper":1.00,"20 Questions":0.11,"ALFWorld pick & place":1.00,"SciWorld grow plant":0.58}
ORDER=["Wordle hard 5","Hangman hard","Mastermind","Minesweeper","20 Questions","ALFWorld pick & place","SciWorld grow plant"]
LETTER=["vocabulary","feedback parser","candidate filter","guess chooser","word proposer (model)"]
WORLD=["observation / goal parser","map and exploration","planner / procedure"]
DCS=["question bank","evidence and verdict"]
GROUPS=[("code_driven_loop","#0F7F73",[("loop skeleton","State tracking")]),
        ("model_calls","#4C78A8",[("model-call helpers","Use the model safely")]),
        ("letter_feedback_solver + Wordle / Hangman leaves","#C7820A",[("vocabulary","Vocabulary"),("feedback parser","Read feedback"),("candidate filter","Hypothesis elimination"),("guess chooser","Query selection"),("word proposer (model)","Model proposes, code checks")]),
        ("grid_nav_controller + SciWorld leaf","#9C755F",[("observation / goal parser","Action grounding"),("map and exploration","Spatial navigation"),("planner / procedure","Planning, procedures")]),
        ("DC leaf","#8E6BB8",[("question bank","Query selection (free text)"),("evidence and verdict","Social reasoning")])]
DECL={"loop skeleton":"code_driven_loop","model-call helpers":"model_calls"}
def declared(task):
    d=json.load(open(WS/f"{TID[task]}_compose/compose.json")); u=set(d["used_nodes"]); g=set(d["used_games"])
    subs=set()
    if "code_driven_loop" in u: subs.add("loop skeleton")
    if "model_calls" in u: subs.add("model-call helpers")
    if "letter_feedback_solver" in u or g&{"task1","task2","task3"}: subs|=set(LETTER)
    if "grid_nav_controller" in u or g&{"task4","task5","task6"}: subs|=set(WORLD)
    if "task7" in g: subs|=set(DCS)
    return subs
INK="#1F2633"; GR="#5B6474"; RED="#C2453D"
o=[];E=[]
def t(x,y,s,fs=19,w=600,c=INK,a="middle"): o.append(f'<text x="{x}" y="{y}" font-size="{fs}" font-weight="{w}" fill="{c}" text-anchor="{a}" stroke="#FFFFFF" stroke-width="5" paint-order="stroke">{s}</text>')
TX=420; SX=1050; SW=300
sy={}; scol={}; y=200; gbox=[]
for g,col,subs in GROUPS:
    y0=y
    for s,ab in subs: sy[s]=y; scol[s]=col; y+=50
    gbox.append((g,col,y0,y-50,subs)); y+=60
ty={n:200+i*((y-60-200)/(len(ORDER)-1)) for i,n in enumerate(ORDER)}
for task in ORDER:
    sh=R[task]["share_of_subcomponent_reused"]; dec=declared(task)
    for s in sy:
        v=sh.get(s,0); x1,y1,x2,y2=TX+14,ty[task],SX-SW/2,sy[s]
        if v>=0.5: st=f'stroke="{scol[s]}" stroke-width="7" stroke-opacity="0.75"'
        elif v>=0.15: st=f'stroke="{scol[s]}" stroke-width="3.5" stroke-opacity="0.7"'
        elif s in dec: st=f'stroke="#8A93A3" stroke-width="2" stroke-dasharray="6 6" stroke-opacity="0.8"'
        else: continue
        E.append(f'<path d="M{x1},{y1} C{(x1+x2)/2},{y1} {(x1+x2)/2},{y2} {x2},{y2}" fill="none" {st}/>')
o+=E
for g,col,y0,y1,subs in gbox:
    o.append(f'<rect x="{SX-SW/2-20}" y="{y0-58}" width="{SW+400}" height="{y1-y0+90}" rx="14" fill="{col}" fill-opacity="0.06" stroke="{col}" stroke-opacity="0.4" stroke-width="1.6"/>')
    t(SX-SW/2-4,y0-32,g,17,700,col,"start")
    for s,ab in subs:
        yy=sy[s]
        o.append(f'<rect x="{SX-SW/2}" y="{yy-19}" width="{SW}" height="38" rx="19" fill="#FFFFFF" stroke="{col}" stroke-width="2.4"/>')
        t(SX,yy+7,s,18,700,INK)
        t(SX+SW/2+24,yy+7,ab,17,600,GR,"start")
for task in ORDER:
    yy=ty[task]; sc=SCORE[task]; low=sc<0.3; fr=R[task]["share_of_harness_lines_from_theta"]
    t(TX-190,yy+7,task.replace("&","&amp;"),20,700,INK,"end")
    o.append(f'<rect x="{TX-176}" y="{yy-17}" width="70" height="34" rx="17" fill="{"#FBE3DC" if low else "#E8F3F0"}" stroke="{RED if low else "#0F7F73"}" stroke-width="2"/>')
    t(TX-141,yy+7,f"{sc:.2f}",18,700,RED if low else "#0F7F73")
    o.append(f'<rect x="{TX-92}" y="{yy-12}" width="90" height="24" rx="4" fill="#EEF1F5"/>')
    o.append(f'<rect x="{TX-92}" y="{yy-12}" width="{90*fr}" height="24" rx="4" fill="#8A93A3"/>')
    t(TX-47,yy+6,f"{fr:.0%}",15,700,INK)
    o.append(f'<circle cx="{TX+14}" cy="{yy}" r="7" fill="{GR}"/>')
t(TX-141,140,"start",16,600,GR); t(TX-141,160,"score",16,600,GR); t(TX-47,140,"code copied",16,600,GR); t(TX-47,160,"from θ",16,600,GR)
t(SX,130,"Sub-component",22,700); t(SX,154,"inside each θ component",16,600,GR); t(SX+SW/2+24,130,"Ability it gives",20,700,INK,"start")
t(60,50,"Which parts of θ each new task reused: copied as code, or only followed as a pattern",25,700,INK,"start")
yl=y-10
for k,(lab,st) in enumerate([("≥ 50% of the sub-component copied",f'stroke="{GR}" stroke-width="7" stroke-opacity="0.75"'),("15–50% copied",f'stroke="{GR}" stroke-width="3.5"'),("named by compose, &lt; 15% copied (followed as a pattern)",'stroke="#8A93A3" stroke-width="2" stroke-dasharray="6 6"')]):
    x=60+k*430; o.append(f'<line x1="{x}" y1="{yl}" x2="{x+60}" y2="{yl}" {st}/>'); t(x+72,yl+6,lab,16,600,INK,"start")
t(60,yl+44,"Copying happens only where the new task matches a dev task (Wordle, Hangman, grow plant); other tasks reuse the loop and solver idea and write new code. grid_nav_controller is not used by any new task.",16,500,GR,"start")
W=1820; H=yl+70
open("subcomp_flow.svg","w").write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica Neue, Helvetica, Arial, sans-serif"><rect width="{W}" height="{H}" fill="#FFFFFF"/>'+"".join(o)+'</svg>')
