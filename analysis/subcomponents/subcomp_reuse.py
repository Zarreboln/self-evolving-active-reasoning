"""Split each theta component into ability-level sub-components and measure, for every new task,
which sub-components its composed start harness reused (copied / adapted / not used).
Sources = what compose saw: T*_compose/nodes/*.py and T*_compose/similar_games/task*.py."""
import ast, json, re, sys, difflib
from pathlib import Path
WS = Path.home()/"evo_b_runs/mz2_test_r4/workspaces"
TASKS = {"T1":"Mastermind","T2":"ALFWorld pick & place","T3":"20 Questions","T4":"Minesweeper",
         "T5":"Wordle hard 5","T6":"Hangman hard","T7":"SciWorld grow plant"}
SRC = {"code_driven_loop":"nodes/code_driven_loop.py","model_calls":"nodes/model_calls.py",
       "letter_feedback_solver":"nodes/letter_feedback_solver.py","grid_nav_controller":"nodes/grid_nav_controller.py",
       "Wordle 5 leaf":"similar_games/task1.py","Wordle 7 leaf":"similar_games/task2.py","Hangman leaf":"similar_games/task3.py",
       "BabyAI GoTo leaf":"similar_games/task4.py","BabyAI Open leaf":"similar_games/task5.py",
       "SciWorld leaf":"similar_games/task6.py","DC leaf":"similar_games/task7.py"}
SUB = {  # sub-component -> function / constant names (global); per-source overrides below
 "vocabulary": "VOCAB VOCAB_TEXT EXTRA EXTRA_TEXT COMMON_TEXT MAIN_TEXT RARE_TEXT GENERAL_TEXT SHORT_TEXT load_vocab base_words inflections vocab_for seed_vocab plural_like wsplit extract_words",
 "feedback parser": "read_rules parse_feedback rejected_words parse_rejected count_invalid guesses_left total_guesses parse_board read_state game_lines pattern_text steps_left",
 "candidate filter": "score_pattern score consistent violations constraints constraint_summary candidates mismatch",
 "guess chooser": "letter_weights opener best_guess entropy letter_score wentropy win_in_two fragment_scores bigram_table ngram_presence letter_choice best_presence word_choice safe_probe",
 "word proposer (model)": "letter_model generate propose verify fallback ask_model",
 "model-call helpers": "make_budget new_turn ok call ask extract_action first_line_item propose_checked parse_vote vote classify budget_ok PlanBudget valid_model_action model_loop ask_model_goal",
 "loop skeleton": "run_episode new_part was_invalid read_int parse_rules update decide model_role last_resort format_action Done",
 "observation / goal parser": "parse_actions norm_colour observation_block parse_obs make_target parse_clause split_and parse_goals parse_goal norm make_pattern name_matches loc_ok is_floor parse_view parse_task mentions match_action",
 "map and exploration": "World Mapper room_of doors_of closed_containers find_parts has_parts explore scan_gain scan_turn front_of neighbours cells_named walk_to_face rot_right rot_left move_failed update_after carry_fits Game",
 "planner / procedure": "Planner plan bulb_state material_label fetch drop_spot choose_action subgoal_done",
 "question bank": "bank check_question follow_up next_bank_question field dict_value parse_case listed_names listed_options phase answer_text turn_no lower_first transcript_of case_text exact_name",
 "evidence and verdict": "bystander_scores bystanders keyword_score confessions panicked fact_sheet vote_prompt vote_notes rank_suspects choose_suspect conflict_answer flat_denial flat_denial_override final_answer",
}
NAME2SUB = {n:s for s,ns in SUB.items() for n in ns.split()}
OVR = {("Hangman leaf","plan"):"guess chooser",("Hangman leaf","decide"):"guess chooser",("Hangman leaf","fits"):"candidate filter",
       ("Hangman leaf","propose"):"word proposer (model)",
       ("letter_feedback_solver","choose"):"guess chooser",("Wordle 7 leaf","choose"):"guess chooser",("Wordle 5 leaf","choose"):"guess chooser",
       ("Wordle 5 leaf","describe"):"word proposer (model)",
       ("grid_nav_controller","fits"):"planner / procedure",("grid_nav_controller","describe"):"observation / goal parser",
       ("grid_nav_controller","ask_model"):"model-call helpers",
       ("BabyAI GoTo leaf","parse_items"):"observation / goal parser",("BabyAI Open leaf","parse_items"):"observation / goal parser",
       ("model_calls","parse_items"):"model-call helpers",("model_calls","one_question"):"model-call helpers",
       ("DC leaf","one_question"):"question bank",("model_calls","run_episode"):"model-call helpers"}
PARENT = {"vocabulary":"letter_feedback_solver","feedback parser":"letter_feedback_solver","candidate filter":"letter_feedback_solver",
          "guess chooser":"letter_feedback_solver","word proposer (model)":"letter_feedback_solver",
          "model-call helpers":"model_calls","loop skeleton":"code_driven_loop",
          "observation / goal parser":"grid nav / SciWorld leaf","map and exploration":"grid nav / SciWorld leaf","planner / procedure":"grid nav / SciWorld leaf",
          "question bank":"DC leaf","evidence and verdict":"DC leaf"}

def units(code):
    """top-level defs/classes and big constants -> {name: source text}"""
    tr = ast.parse(code); lines = code.splitlines(); out = {}
    for n in tr.body:
        if isinstance(n,(ast.FunctionDef,ast.ClassDef)): name = n.name
        elif isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.end_lineno-n.lineno>=5: name = n.targets[0].id
        else: continue
        s = n.lineno-1-len(getattr(n,"decorator_list",[]))
        out[name] = "\n".join(lines[s:n.end_lineno])
    return out
def norm(s): return [re.sub(r"\s+"," ",l).strip() for l in s.splitlines() if l.strip() and not l.strip().startswith("#")]
def sim(a,b):
    A,B = norm(a),norm(b)
    if not A or not B: return 0.0
    return difflib.SequenceMatcher(None,A,B,autojunk=False).ratio()
def words(s): return set(re.findall(r"[a-z]{4,}",s))

res = {}; unmapped = set()
for T,tname in TASKS.items():
    d = WS/f"{T}_compose"; H = units((d/"harness.py").read_text())
    Hw = {k:words(v) for k,v in H.items()}
    per = {s:{"lines":0,"copied":0,"adapted":0} for s in SUB}
    for src,rel in SRC.items():
        for name,code in units((d/rel).read_text()).items():
            sub = OVR.get((src,name)) or NAME2SUB.get(name)
            if sub is None: unmapped.add((src,name)); continue
            n = len(norm(code))
            if name.isupper() or name.endswith("_TEXT"):   # word-list data: share of its words present in one harness constant
                w = words(code); best = max((len(w & hw)/max(1,len(w)) for hw in Hw.values()), default=0)
            else:
                cand = [H[name]] if name in H else []
                cand += [v for k,v in H.items() if k!=name and abs(len(v)-len(code))<0.6*len(code)]
                best = max((sim(code,c) for c in cand), default=0)
            per[sub]["lines"] += n
            if best>=0.8: per[sub]["copied"] += n
            elif best>=0.4: per[sub]["adapted"] += n
    res[tname] = per
    print(T, tname)
    for s,v in per.items():
        if v["copied"] or v["adapted"]: print(f"   {s:28s} copied {v['copied']:5d}  adapted {v['adapted']:5d}  (of {v['lines']} source lines)")
json.dump({"tasks":res,"parent":PARENT,"sub":SUB}, open("subcomp_reuse.json","w"), indent=1)
if unmapped: print("UNMAPPED:", sorted(unmapped))
