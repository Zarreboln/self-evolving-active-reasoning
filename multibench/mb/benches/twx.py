"""TextWorldExpress (pip `textworld-express` 1.1.0, Apache-2.0; Jansen & Cote 2022), one bench per game.

The simulator, its observations, its valid-action lists, its "Unknown action" reply, its score and its
success / failure flags are TextWorldExpress's own. The adapter fixes three things:

  * Difficulty. Each subtask is one fixed `gameParams` string (below). `tales` is the setting TALES
    (microsoft/tale-suite, tales/textworld_express/twx_data.py) evaluates, so numbers can be put next to
    TALES's; `medium` / `hard` are ours, chosen so that the designed pairs share a surface:
    coin/medium <-> mapreader/medium (6 rooms, doors), coin/hard <-> mapreader/hard (11 rooms, doors).
    TWC's medium follows the TWC paper's medium level (one room, 2-3 objects); its hard level (two rooms,
    6-7 objects) exceeds TextWorldExpress's cap of 4 objects, so twc/hard is the cap: 3 rooms, 4 objects.
  * Instances are seeds from TextWorldExpress's own folds: search = train (seeds 0-999), selection = dev
    (10000-10999), test = test (20000-20999), and each game is generated with the matching `gameFold`
    (for TWC and CookingWorld the fold also holds out objects / ingredients, so test objects are unseen).
  * The first observation is the task description followed by the opening observation, as TALES shows
    it. The step budget is 100 actions (TextWorldExpress's default `envStepLimit`).

score   = max(TextWorldExpress's normalised score, 0) (1 on success; partial credit, e.g. MapReader pays 0.5
          for holding the coin; the raw value is kept as `raw_score`)
success = TextWorldExpress's `tasksuccess`
"""
from __future__ import annotations

import functools
import threading

from mb.core import TextEnv

GAMES = {
    "twx_coin": ("coin", {
        "tales": "numLocations=1, numDistractorItems=5, limitInventorySize=0",
        "medium": "numLocations=6, numDistractorItems=5, includeDoors=1, limitInventorySize=0",
        "hard": "numLocations=11, numDistractorItems=5, includeDoors=1, limitInventorySize=0"}),
    "twx_mapreader": ("mapreader", {
        "tales": "numLocations=2, maxDistanceApart=1, maxDistractorItemsPerLocation=2, includeDoors=0, limitInventorySize=0",
        "medium": "numLocations=6, maxDistanceApart=3, maxDistractorItemsPerLocation=2, includeDoors=1, limitInventorySize=0",
        "hard": "numLocations=11, maxDistanceApart=5, maxDistractorItemsPerLocation=2, includeDoors=1, limitInventorySize=0"}),
    "twx_twc": ("twc", {
        "tales": "numLocations=1, numItemsToPutAway=1, includeDoors=0, limitInventorySize=0",
        "medium": "numLocations=1, numItemsToPutAway=3, includeDoors=0, limitInventorySize=0",
        "hard": "numLocations=3, numItemsToPutAway=4, includeDoors=0, limitInventorySize=0"}),
    "twx_cooking": ("cookingworld", {
        "tales": "numLocations=1, numIngredients=2, numDistractorItems=5, includeDoors=0, limitInventorySize=0",
        "medium": "numLocations=6, numIngredients=3, numDistractorItems=5, includeDoors=1, limitInventorySize=0"}),
    "twx_arithmetic": ("arithmetic", {"tales": ""}),     # no parameters in TextWorldExpress
    "twx_sorting": ("sorting", {"tales": ""}),
}
_TEXT = {"world": "yes", "observation": "text percept", "cost": "steps", "stop": "task done"}
DIMENSIONS = {
    "twx_coin": {**_TEXT, "hypotheses": "structured (unseen rooms)"},
    "twx_mapreader": {**_TEXT, "hypotheses": "given (map)"},
    "twx_twc": {**_TEXT, "hypotheses": "model knowledge (object locations)"},
    "twx_cooking": {**_TEXT, "hypotheses": "given (recipe)"},
    "twx_arithmetic": {**_TEXT, "hypotheses": "given (math problem)"},
    "twx_sorting": {**_TEXT, "hypotheses": "model knowledge (units)"},
}
RESPONDER = {g: None for g in GAMES}
MAX_STEPS = 100
_FOLD = {"search": "train", "selection": "dev", "test": "test"}

# One JVM per live episode is the costly part (~0.5 s, one process each). Finished episodes return
# theirs here; reset() regenerates the whole game from (game, params, seed, fold), so reuse is exact.
_IDLE, _IDLE_LOCK = [], threading.Lock()


def _acquire():
    with _IDLE_LOCK:
        if _IDLE:
            return _IDLE.pop()
    import textworld_express as twx
    return twx.TextWorldExpressEnv(envStepLimit=MAX_STEPS + 10)   # our budget ends the episode first


def _release(sim):
    with _IDLE_LOCK:
        _IDLE.append(sim)


@functools.lru_cache(maxsize=None)
def _seeds(game):
    """{fold: [seed, ...]} from TextWorldExpress's own fold lists."""
    sim = _acquire()
    try:
        sim.load(game, "")
        return {"train": list(sim.getValidSeedsTrain()), "dev": list(sim.getValidSeedsDev()),
                "test": list(sim.getValidSeedsTest())}
    finally:
        _release(sim)


def _fold_of(game, seed):
    for fold, seeds in _seeds(game).items():
        if seed in seeds:
            return fold
    raise ValueError(f"seed {seed} is in no TextWorldExpress fold")


def instances(bench, subtask, split, limit=None):
    out = [str(s) for s in _seeds(GAMES[bench][0])[_FOLD[split]]]
    return out[:limit] if limit else out


class TWXEnv(TextEnv):
    max_steps = MAX_STEPS

    def __init__(self, bench, subtask, instance, responder=None):
        self.bench = bench
        super().__init__(subtask, instance)
        game, params = GAMES[bench][0], GAMES[bench][1][subtask]
        seed = int(instance)
        self._sim = _acquire()
        obs, info = self._sim.reset(seed=seed, gameFold=_fold_of(game, seed), gameName=game,
                                    gameParams=params, generateGoldPath=True)
        self._gold = list(self._sim.getGoldActionSequence())
        self.instructions = info["taskDescription"] + "\n\n" + obs      # as TALES shows it
        self._valid = sorted(info["validActions"])
        self.raw_score, self._won = 0.0, False

    def admissible(self):
        return list(self._valid)

    def _act(self, action):
        obs, _, done, info = self._sim.step(action)
        self._valid = sorted(info["validActions"])
        self.raw_score = float(info["score"])
        self._won = bool(info["tasksuccess"])
        if done or info["taskfailure"]:
            self.done = True
        if self.done:
            self._free()
        return obs

    def _on_budget_exhausted(self):
        self._free()

    def _free(self):
        sim, self._sim = getattr(self, "_sim", None), None
        if sim is not None:
            _release(sim)

    def __del__(self):
        self._free()

    def score(self):
        return max(self.raw_score, 0.0)

    def success(self):
        return self._won

    def result(self):
        return {**super().result(), "raw_score": self.raw_score}

    def _oracle_plan(self):
        return list(self._gold)


def make(bench, subtask, instance, responder=None):
    return TWXEnv(bench, subtask, instance, responder)
