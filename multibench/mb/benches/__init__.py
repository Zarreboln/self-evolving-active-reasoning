"""The suite: one uniform handle per bench, imported lazily (ScienceWorld, ALFWorld, WebShop and DBBench are heavy).

    from mb.benches import get
    b = get("alfworld")
    b.subtasks, b.dimensions, b.responder
    b.instances(subtask, split, limit=None) -> [instance key]
    b.make(subtask, instance, responder=None) -> TextEnv
"""
from __future__ import annotations

import importlib
from types import SimpleNamespace

BENCHES = ["wordle", "twentyq", "gn", "dc", "sp",
           "mastermind", "hangman", "minesweeper", "guessnumber", "guesswho",
           "circuit", "movierec", "boxinggym", "blicket",
           "babyai", "alfworld", "sciworld",
           "twx_coin", "twx_mapreader", "twx_twc", "twx_cooking", "twx_arithmetic", "twx_sorting",
           "questbench", "clemwordle", "clemwordle_critic", "dbbench"]
_AR = {"gn", "dc", "sp"}
_TA = {"mastermind", "hangman", "minesweeper", "guessnumber", "guesswho"}
_MTP = {"circuit", "movierec"}
_TWX = {"twx_coin", "twx_mapreader", "twx_twc", "twx_cooking", "twx_arithmetic", "twx_sorting"}


def get(name):
    if name in _MTP:
        m = importlib.import_module("mb.benches.mtp")
        return SimpleNamespace(
            name=name, subtasks=list(m.SUBTASKS), dimensions=m.DIMENSIONS[name],
            responder=m.RESPONDER[name],
            instances=lambda subtask, split, limit=None: m.instances(name, subtask, split, limit),
            make=lambda subtask, instance, responder=None: m.make(name, subtask, instance, responder))
    if name in _TWX:
        m = importlib.import_module("mb.benches.twx")
        return SimpleNamespace(
            name=name, subtasks=list(m.GAMES[name][1]), dimensions=m.DIMENSIONS[name],
            responder=m.RESPONDER[name],
            instances=lambda subtask, split, limit=None: m.instances(name, subtask, split, limit),
            make=lambda subtask, instance, responder=None: m.make(name, subtask, instance, responder))
    if name in _TA:
        m = importlib.import_module("mb.benches.tagames")
        return SimpleNamespace(
            name=name, subtasks=list(m.GAMES[name]), dimensions=m.DIMENSIONS[name],
            responder=m.RESPONDER[name],
            instances=lambda subtask, split, limit=None: m.instances(name, subtask, split, limit),
            make=lambda subtask, instance, responder=None: m.make(name, subtask, instance, responder))
    if name in _AR:
        m = importlib.import_module("mb.benches.arbench")
        return SimpleNamespace(
            name=name, subtasks=list(m.SUBTASKS), dimensions=m.DIMENSIONS[name],
            responder=m.RESPONDER[name],
            instances=lambda subtask, split, limit=None: m.instances(name, subtask, split, limit),
            make=lambda subtask, instance, responder=None: m.make(name, subtask, instance, responder))
    m = importlib.import_module(f"mb.benches.{name}")
    return SimpleNamespace(name=name, subtasks=list(m.SUBTASKS), dimensions=m.DIMENSIONS,
                           responder=m.RESPONDER, instances=m.instances, make=m.make)
