"""clembench's Wordle and its two variants (clp-research/clembench, wordle/master.py, MIT), game logic re-implemented
line by line because clemcore's game loop cannot be driven one action at a time.

  plain       `wordle`             the guesser alone
  withclue    `wordle_withclue`    the guesser also gets a New York Times crossword clue for the word
  withcritic  `wordle_withcritic`  (bench clemwordle_critic) clue, and every guess first goes to a critic
                                   played by the run's responder, whose agreement and reason the guesser
                                   sees before committing a guess

Taken from clembench unchanged (mb/vendor/clembench_wordle: prompts, language keywords and config from
the current v3.0 instance files, the 12,953-word allowed list): the prompts; the parse (a reply must start
with "explanation:" and hold "guess:" exactly once after it; the critic's likewise with "agreement:");
the rules (a guess must be alphabetic, 5 letters, and in the allowed list; an unknown 5-letter word is
re-prompted with clembench's text, the 6th in a row aborts; any other violation, and any unparsable
critic reply, aborts at once); 6 committed guesses; the letter feedback (GuessValidator); every message
the game master sends. clemcore sends an initial prompt and the first context as two user messages that
its backends merge with a blank line; here they are one instruction text.

Instances: clembench ships 30 target words per release (10 high-, 20 medium-frequency), each with its
clue, and regenerating more needs the Kaggle NYT-clue dataset. The instances here are the 170 distinct
(word, clue) pairs of every released instance file (v0.9, v1.0, v1.6, v2.0, v3.0), all played with the
current rules and prompts; the split is a stable hash of the word (test share 0.5, so >= 70 test words),
the same word set for every variant. Responder settings for the critic (temperature 0, at most 300 new
tokens) are ours; clembench's default is the guesser's own model.

score   = clembench's main score (BENCH_SCORE, "speed") / 100: on a win, plain Wordle pays 100/100/100/50/
          30/20 for a win at guess 1..6 and the clue variants pay 100/n; a loss pays 0. An aborted
          episode has BENCH_SCORE NaN in clembench (kept as `bench_score`, with `aborted`); its score
          here is 0
success = the target word was guessed
"""
from __future__ import annotations

import functools
import json
import math
import os
import re

from mb.core import TextEnv, hash_split

BENCH = "clemwordle"
SUBTASKS = {"plain": "wordle", "withclue": "wordle_withclue"}
DIMENSIONS = {"world": "no", "hypotheses": "enumerable", "observation": "rule",
              "cost": "guesses", "stop": "self"}
RESPONDER = None
_VENDOR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vendor", "clembench_wordle")
SPEED_SCORES = {1: 100, 2: 100, 3: 100, 4: 50, 5: 30, 6: 20}
CRITIC_MAX_TOKENS = 300


@functools.lru_cache(maxsize=None)
def _game():
    g = json.load(open(os.path.join(_VENDOR, "game.json")))
    words = dict(g["lang_keywords"])
    words["official_words_list"] = frozenset(open(os.path.join(_VENDOR, "allowed_words.txt")).read().split())
    return g, words


@functools.lru_cache(maxsize=None)
def _targets():
    return {r["target_word"]: r for r in json.load(open(os.path.join(_VENDOR, "targets.json")))}


def instances(subtask, split, limit=None):
    out = [w for w in sorted(_targets()) if hash_split(f"clemwordle/{w}", test=0.5, selection=0.25) == split]
    return out[:limit] if limit else out


# ------------------------------------------------------------------ clembench's functions
class _Violation(Exception):
    def __init__(self, key, unknown_word=False):
        super().__init__(key)
        self.key, self.unknown_word = key, unknown_word


def parse_response(response, words, critic=False):
    """master.parse_response: (content, explanation) or _Violation."""
    if not response or not response.lower().startswith(words["explanation_lang"].lower()):
        raise _Violation("INVALID_START_WORD")
    response = response.strip()
    explanation_pattern = re.compile(rf"{words['explanation_lang']}([^\n]*)", re.IGNORECASE)
    prefix = words["agreement_lang"] if critic else words["guess_lang"]
    content_pattern = re.compile(rf"{prefix}([^\n]*)", re.IGNORECASE)
    m = explanation_pattern.search(response)
    region = response[m.end():] if m else ""
    found = content_pattern.findall(region)
    if len(found) != 1:
        raise _Violation("MORE_THAN_ONE_GUESS")
    return found[0].strip().lower(), (m.group(1).strip() if m else "")


def validate_guess(guess, words):
    if not guess.isalpha() or " " in guess:
        raise _Violation("INVALID_FORMAT")
    if len(guess) != words["max_word_length"]:
        raise _Violation("INVALID_WORD_LENGTH")
    if guess not in words["official_words_list"]:
        raise _Violation("NOT_VALID_WORD_FOR_GAME", unknown_word=True)


def validate_agreement(agreement, words):
    if not agreement.isalpha() or " " in agreement:
        raise _Violation("INVALID_FORMAT")
    if agreement not in words["agreement_match_keywords_lang"]:
        raise _Violation("NOT_VALID_CRITIC_WORD")


def letter_feedback(guess, target):
    """utils/guessvalidator.GuessValidator.validate."""
    if guess == target:
        return " ".join(l + "<green>" for l in guess)
    result, rest = ["red"] * len(target), list(target)
    for i in range(len(target)):
        if guess[i] == rest[i]:
            result[i], rest[i] = "green", None
    for i in range(len(target)):
        if result[i] != "green" and guess[i] in rest:
            result[i] = "yellow"
            rest[rest.index(guess[i])] = None
    return " ".join(f"{guess[i]}<{result[i]}>" for i in range(len(target)))


def _fmt_tail(w, second):
    return (f"{w['error_prompt_text']['INVALID_FORMAT']}\n"
            f"{w['explanation_lang']} {w['explanataion_details_lang']}\n{second}")


def reprompt_text(w, key):
    return (f"{w['error_prompt_text'][key]} {w['error_prompt_text']['RETRY']}\n\n"
            + _fmt_tail(w, f"{w['guess_lang']} {w['guess_word_lang']}"))


def feedback_text(w, feedback):
    return f"{w['guess_feedback_lang']} {feedback}\n\n" + _fmt_tail(w, f"{w['guess_lang']} {w['guess_word_lang']}")


def critic_reply_text(w, clue, explanation, agreement):
    return (f"{w['clue_lang']} {clue}\n{w['guess_agreement_lang']} {agreement}\n"
            f"{w['agreement_explanation_lang']} {explanation}\n\n"
            + _fmt_tail(w, f"{w['guess_lang']} {w['guess_word_lang']}"))


def to_critic_text(w, clue, explanation, guess, initial):
    head = f"{w['clue_lang']} {clue}\n{w['explanation_lang']} {explanation}\n{w['guess_lang']} {guess}"
    if initial:
        return head
    return head + "\n\n" + _fmt_tail(w, f"{w['agreement_lang']} {w['agreement_word_lang']}")


# ------------------------------------------------------------------ the env
class ClemWordleEnv(TextEnv):
    reads_full_reply = True
    invalid_ends_episode = True        # clembench aborts on any malformed reply (smoke skips its garbage move)
    bench = BENCH

    def __init__(self, subtask, instance, responder=None):
        self.bench = "clemwordle_critic" if subtask == "withcritic" else BENCH
        super().__init__(subtask, instance)
        g, self._w = _game()
        t = _targets()[instance]
        self._target, self._clue = t["target_word"], t["target_word_clue"]
        self._critic = subtask == "withcritic"
        self._game_name = "wordle_withcritic" if self._critic else SUBTASKS[subtask]
        cfg = g["common_config"]
        self._max_rounds = cfg["n_turns"]
        self._max_retry = cfg["max_retry_per_error"]["NOT_VALID_WORD_FOR_GAME"]
        if self._critic:
            if responder is None:
                raise ValueError("wordle_withcritic needs a responder to play the critic")
            self._responder = responder
            self._critic_msgs = []
            self.instructions = g["guesser_withcritic_prompt"] + "\n\n" + f"{self._w['clue_lang']} {self._clue}"
        elif subtask == "withclue":
            self.instructions = g["guesser_withclue_prompt"] + "\n\n" + f"{self._w['clue_lang']} {self._clue}"
        else:
            self.instructions = g["guesser_prompt"]
        self._critic_prompt = g["critic_prompt"]
        self.max_steps = self._max_rounds * (1 + self._max_retry) * (2 if self._critic else 1)
        self._round, self._reprompts = 0, 0
        self._awaiting_critic = True
        self.outcome = None            # "success" | "failure" | "aborted"
        self.guesses, self.committed, self.feedbacks, self.critic_judgements = [], [], [], []

    # one guesser reply
    def _act(self, reply):
        w = self._w
        try:
            guess, explanation = parse_response(reply, w)
            validate_guess(guess, w)
        except _Violation as e:
            if e.unknown_word:
                self._reprompts += 1
                if self._reprompts > self._max_retry:
                    return self._abort(e.key)
                return reprompt_text(w, e.key)
            return self._abort(e.key)
        self._reprompts = 0
        if self._critic and self._awaiting_critic:
            self.guesses.append(guess)
            return self._ask_critic(guess, explanation)
        if self._critic:
            self.guesses.append(guess)
            self.committed.append(guess)
            self._awaiting_critic = True
        else:
            self.guesses.append(guess)
            self.committed.append(guess)
        fb = letter_feedback(guess, self._target)
        self.feedbacks.append(fb)
        if guess == self._target:
            return self._finish("success", "game_result = WIN")
        if self._round + 1 >= self._max_rounds:
            return self._finish("failure", "game_result = LOSS")
        self._round += 1
        return feedback_text(w, fb)

    def _ask_critic(self, guess, explanation):
        w = self._w
        content = to_critic_text(w, self._clue, explanation, guess, initial=self._round == 0)
        if not self._critic_msgs:
            content = self._critic_prompt + "\n\n" + content
        self._critic_msgs.append({"role": "user", "content": content})
        out = self._responder(list(self._critic_msgs), temperature=0.0, max_tokens=CRITIC_MAX_TOKENS) or ""
        self._critic_msgs.append({"role": "assistant", "content": out})
        try:
            agreement, why = parse_response(out, w, critic=True)
            validate_agreement(agreement, w)
        except _Violation as e:
            return self._abort("critic " + e.key)
        self.critic_judgements.append(agreement)
        self._awaiting_critic = False
        return critic_reply_text(w, self._clue, why, agreement)

    def _abort(self, why):
        return self._finish("aborted", f"game_result = ABORT ({why})")

    def _finish(self, outcome, text):
        self.outcome = outcome
        self.done = True
        return text

    def _on_budget_exhausted(self):         # cannot happen before the game's own end; kept for safety
        if self.outcome is None:
            self.outcome = "aborted"

    def bench_score(self):
        """clembench's BENCH_SCORE."""
        if self.outcome == "success":
            n = self._round + 1
            return float(SPEED_SCORES[n]) if self._game_name == "wordle" else round(100 / n, 2)
        if self.outcome == "failure":
            return 0.0
        return math.nan

    def score(self):
        s = self.bench_score()
        return 0.0 if math.isnan(s) else s / 100

    def success(self):
        return self.outcome == "success"

    def result(self):
        return {**super().result(), "bench_score": self.bench_score(), "aborted": self.outcome == "aborted",
                "guesses": self.guesses, "critic_judgements": self.critic_judgements}

    def _oracle_next(self):
        return f"explanation: oracle\nguess: {self._target}"


def make(subtask, instance, responder=None):
    return ClemWordleEnv(subtask, instance, responder)
