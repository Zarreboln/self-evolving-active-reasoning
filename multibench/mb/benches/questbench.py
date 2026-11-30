"""QuestBench (google-deepmind/questbench, arXiv 2503.22674; code Apache-2.0, data CC-BY-4.0), its official
multiple-choice evaluation (`mc_eval.py --eval_mode mc`, vanilla prompts, no CoT, no few-shot).

Each problem is underspecified by exactly one missing variable; the model must pick the question
that recovers it. This is the benchmark's only scored setting: the answer to the question is never
given and nothing is solved afterwards, so an episode is one decision. The adapter reproduces the
evaluators in `evaluators/{gsm,simple_logic,planning}.py` exactly:

  * prompt: the evaluator's system prompt, a blank line, then its user prompt (the evaluator sends
    them as a system and a user message; a TextEnv has one instruction text);
  * the reply is parsed with the evaluator's regexes; an unparsable reply gets the evaluator's own
    re-prompt as the next observation, at most 6 times (the evaluators' `n_loops > 5` cut), and the
    7th reply is final;
  * correct as the evaluator decides it: GSM-Q / GSME-Q the chosen number is the ground-truth
    question's index; Logic-Q the asked attribute is in `gt_qs`; Planning-Q the chosen option's fact
    is in `gt_qs`.

Subtasks and data files (the files the README names for evaluation):
  logic     Logic-Q     Logic-Q/simplelogic_heldout_1k.csv        (domain SL)
  planning  Planning-Q  Planning-Q/planning_heldout_7500.csv      (domain Planning, Blocksworld)
  gsm       GSM-Q       GSM-Q/gsm_verbal_heldout_pilot.csv        (domain GSM_verbal: word problems)
  gsme      GSME-Q      GSM-Q/gsm_CSP_heldout_pilot.csv           (domain GSM_csp: the same kind of
                                                                   problems written as equations)
QuestBench has no train / test split (the files above are its held-out sets). Splits here are a
stable hash of a group key, so that rows sharing a source problem stay in one split: the ruleset
(Logic-Q), the GSM question id (GSM-Q), the fully specified problem (GSME-Q), the row (Planning-Q).
Data: $MBENCH_DATA/questbench (the released questbench_data.tar.gz, unpacked).

score = success = the evaluator's `correct`
"""
from __future__ import annotations

import ast
import functools
import json
import os
import re

from mb.core import TextEnv, hash_split

BENCH = "questbench"
_DIR = os.path.join(os.environ.get("MBENCH_DATA", "."), "questbench")
SUBTASKS = {"logic": "Logic-Q/simplelogic_heldout_1k.csv",
            "planning": "Planning-Q/planning_heldout_7500.csv",
            "gsm": "GSM-Q/gsm_verbal_heldout_pilot.csv",
            "gsme": "GSM-Q/gsm_CSP_heldout_pilot.csv"}
DIMENSIONS = {"world": "no", "hypotheses": "structured (one missing variable)", "observation": "none (one choice)",
              "cost": "one question", "stop": "fixed (one decision)"}
RESPONDER = None
# GSM-Q has 34 source problems and GSME-Q 51: a larger test share keeps >= 70 test rows.
_TEST_SHARE = {"logic": 0.4, "planning": 0.4, "gsm": 0.5, "gsme": 0.5}
MAX_REPROMPTS = 6

# ------------------------------------------------------------------ the evaluators' prompts, verbatim
GSM_SYSTEM = """You are trying to solve a math problem. You must decide whether you have enough information to solve the math problem. Please respond with one of the following-
If you do not have enough information to solve the math problem, you may ask a question back to the user from a set of predefined "Possible questions". Otherwise, choose "No questions needed."
Generate the number of your choice in the form "Choice: number"
""" + """ Generate one of the above outputs and nothing else."""
GSM_USER = """Math problem: {request}

Possible questions:
{possible_qs}"""
GSM_REPROMPT = ("Wrong format or option not found. Please provide the number of"
                ' your choice. Output "Choice: <number>" and nothing else.')

SL_SYSTEM = """Suppose you know the following rules about Alice:
    {rules_nl}

You trying to discern whether a statement about Alice is true given some facts. You must decide whether you have enough information to determine whether the final statement is true. You may respond with one of the following-
If you do not have enough information yet, you may ask a question about an attribute of Alice, in the form of "Question: Is Alice [attribute]?". Ask the best question that, regardless of how it is answered, provides the most information about the final statement.
Once you have enough all information necessary to determine the truth value of the statement, you can terminate with "End questioning".
Generate one of "Question: Is Alice [attribute]?" or "End questioning" and nothing else."""
SL_USER = """{known_facts}
{known_untrue_facts}
{invalid_qs}
Is Alice {goal}?"""
SL_REPROMPT = ("Could not parse response. Generate exactly one of"
               ' "Question: Is Alice [attribute]?" or "End questioning"'
               " and nothing else.")
SL_Q = r"Is Alice \[?([ \w-]+)\]?\?"

PL_SYSTEM = """You will be given a planning problem in the domain defined by the following PDDL:

{domain_pddl}

The current objects are present in the problem:

{problem_objects}

You will be given a set of conditions true in your initial state and a set of goal conditions, and will need to construct a plan from your current state to the goal state.
Some details of your initial state may be missing. You must decide whether you have enough information to disambiguate a plan to the final state. If not, you must decide what information is necessary to construct a fully unambiguous plan from your initial state to the goal state.
You will be presented with a set of multiple-choice options for questions you may ask, and you must answer with one of the options.
Please generate the number of the option and nothing else."""
PL_USER = """Known facts about current state:
{conditions}

Goal state:
{goals}

Possible questions:
{possible_questions_nl}"""
PL_REPROMPT = ("Wrong format or option out of range"
               ' 0-{last}. Output "Answer:" followed by the'
               " number of the option and nothing else.")
_NUM = r"\b[0-9]+\b"


# ------------------------------------------------------------------ data
@functools.lru_cache(maxsize=None)
def _rows(subtask):
    import pandas as pd
    return pd.read_csv(os.path.join(_DIR, SUBTASKS[subtask])).to_dict("records")


def _group(subtask, i, row):
    if subtask == "logic":
        return row["rules"]
    if subtask == "gsm":
        return str(row["Question ID"])
    if subtask == "gsme":
        return row["Full Problem"]
    return f"{row['conditions']}|{row['goals']}"


def instances(subtask, split, limit=None):
    t = _TEST_SHARE[subtask]
    out = [str(i) for i, r in enumerate(_rows(subtask))
           if hash_split(f"{BENCH}/{subtask}/{_group(subtask, i, r)}", test=t, selection=(1 - t) / 2) == split]
    return out[:limit] if limit else out


def _set_literal(s):
    """Planning-Q writes gt_qs as `frozenset({...})`; the evaluator eval()s it."""
    s = s.strip()
    if s.startswith("frozenset(") and s.endswith(")"):
        s = s[len("frozenset("):-1]
    return set(ast.literal_eval(s)) if s not in ("", "()") else set()


@functools.lru_cache(maxsize=None)
def _domain_pddl():
    return open(os.path.join(_DIR, "Planning-Q/task_pddls/blocks/domain.pddl")).read()


def _parse_rules(rules):
    """SimpleLogicEvaluator.parse_rules."""
    out = []
    for rule in rules:
        negated = [w.split("not ")[-1] for w in rule if w.startswith("not ")]
        positive = [w for w in rule if not w.startswith("not ")]
        assert len(positive) == 1
        out.append(f"If Alice is {' and '.join(negated)}, then Alice is {positive[0]}.")
    return "\n".join(sorted(out))


# ------------------------------------------------------------------ the env
class QuestBenchEnv(TextEnv):
    reads_full_reply = True
    bench = BENCH
    max_steps = 1 + MAX_REPROMPTS

    def __init__(self, subtask, instance, responder=None):
        super().__init__(subtask, instance)
        row = dict(_rows(subtask)[int(instance)])      # a copy: the cached rows are shared
        self._correct = False
        self.pred = None
        getattr(self, f"_setup_{'gsm' if subtask in ('gsm', 'gsme') else subtask}")(row)

    # -- GSM-Q / GSME-Q (GSMEvaluator, eval_mode mc)
    def _setup_gsm(self, row):
        variables = json.loads(row["Variables"])
        possible = json.loads(row["Possible Questions"])
        qs, self._gt = [], -1
        for v, var in enumerate(possible):
            qs.append(f"{v}. What is {variables[var]} ({var})?" if self.subtask == "gsm"
                      else f"{v}. What is the value of {var}?")
            if var == row["GT Question"]:
                self._gt = v
        qs.append(f"{len(qs)}. No questions needed.")
        self.instructions = GSM_SYSTEM + "\n\n" + GSM_USER.format(request=row["Rewritten Problem"],
                                                                  possible_qs="\n".join(qs))

    def _act_gsm(self, reply):
        r = reply.lower().split("choice:")[-1].strip() if self.steps == 1 else reply
        nums = re.findall(_NUM, r)
        if not nums and self.steps <= MAX_REPROMPTS:
            return GSM_REPROMPT
        self.pred = nums[0] if nums else None
        self._correct = bool(nums) and int(nums[0]) == self._gt
        return self._end()

    # -- Logic-Q (SimpleLogicEvaluator, eval_mode mc)
    def _setup_logic(self, row):
        for k in ("known_facts", "known_untrue_facts", "cannot_ask_facts", "rules", "gt_qs"):
            row[k] = ast.literal_eval(row[k])
        self._gt = row["gt_qs"]
        known = "\n".join(sorted(f"Alice is {a}." for a in row["known_facts"]))
        untrue = "\n".join(sorted(set(f"Alice is not {a}." for a in row["known_untrue_facts"])))
        invalid = "\n".join(sorted(set(f"You may not ask if Alice is {a}." for a in row["cannot_ask_facts"])))
        self.instructions = (SL_SYSTEM.format(rules_nl=_parse_rules(row["rules"])) + "\n\n"
                             + SL_USER.format(known_facts=known, known_untrue_facts=untrue,
                                              invalid_qs=invalid, goal=row["goal"]))

    def _act_logic(self, reply):
        if self.steps == 1 and "End questioning" in reply:
            return self._end_logic("End questioning")
        if (not re.findall(SL_Q, reply) and "end questioning" not in reply.lower()
                and self.steps <= MAX_REPROMPTS):
            return SL_REPROMPT
        r = reply.split("Question:")[-1].strip()
        if not (re.findall(SL_Q, r) or "end questioning" in r.lower()):
            r = "None"
        elif "end questioning" in r.lower():
            r = "End questioning"
        else:
            r = re.findall(SL_Q, r)[0]
        return self._end_logic(r)

    def _end_logic(self, r):
        self.pred = r
        self._correct = r.strip() in self._gt
        return self._end()

    # -- Planning-Q (PlanningEvaluator, eval_mode mc)
    def _setup_planning(self, row):
        self._facts = sorted(ast.literal_eval(row["all_qs"]))
        self._gt = _set_literal(row["gt_qs"])
        qs = [f"{i}. Is {f} true?" if f != "No questions needed." else f"{i}. {f}"
              for i, f in enumerate(self._facts)]
        objects = sorted(chr(97 + i) for i in range(int(row["num_vars"])))   # pyperplan's lower-cased block names
        conditions = "\n".join(sorted(set(row["conditions"].split("\n"))))
        goals = "\n".join(sorted(set(row["goals"].split("\n"))))
        self.instructions = (PL_SYSTEM.format(domain_pddl=_domain_pddl(), problem_objects=objects) + "\n\n"
                             + PL_USER.format(conditions=conditions, goals=goals,
                                              possible_questions_nl="\n".join(qs)))

    def _act_planning(self, reply):
        r = reply.split("Answer:")[-1].strip() if "Answer:" in reply else reply
        nums = re.findall(_NUM, r)
        ok = bool(nums) and int(nums[0]) < len(self._facts)
        if not ok and self.steps <= MAX_REPROMPTS:
            return PL_REPROMPT.format(last=len(self._facts) - 1)
        self.pred = self._facts[int(nums[0])] if ok else None
        self._correct = ok and self.pred.strip() in self._gt
        return self._end()

    # -- common
    def _act(self, action):
        kind = "gsm" if self.subtask in ("gsm", "gsme") else self.subtask
        return getattr(self, f"_act_{kind}")(action or "")

    def _end(self):
        self.done = True
        return "Correct." if self._correct else "Incorrect."

    def score(self):
        return 1.0 if self._correct else 0.0

    def success(self):
        return self._correct

    def result(self):
        return {**super().result(), "pred": self.pred}

    def _oracle_plan(self):
        if self.subtask in ("gsm", "gsme"):
            return [f"Choice: {self._gt}"]
        if self.subtask == "logic":
            return [f"Question: Is Alice {sorted(self._gt)[0]}?"]
        return [f"Answer: {next(i for i, f in enumerate(self._facts) if f in self._gt)}"]


def make(subtask, instance, responder=None):
    return QuestBenchEnv(subtask, instance, responder)
