"""clembench's `wordle_withcritic`, a bench of its own because the critic is an LLM-played role (the run's
responder) and the other two variants have none. Everything is in mb/benches/clemwordle.py."""
from __future__ import annotations

from mb.benches import clemwordle as _c

BENCH = "clemwordle_critic"
SUBTASKS = {"withcritic": "wordle_withcritic"}
DIMENSIONS = {**_c.DIMENSIONS, "observation": "rule + model opinion"}
RESPONDER = "llm"


def instances(subtask, split, limit=None):
    return _c.instances(subtask, split, limit)


def make(subtask, instance, responder=None):
    return _c.ClemWordleEnv(subtask, instance, responder)
