"""WebShop (text), one subtask per product category, with the full product set and human goals.

Source: princeton-nlp/WebShop at the commit AgentBench's function-calling release pins (64fa2a5),
with AgentBench's patch (full 1.18M-product set and its Lucene index, spaCy en_core_web_lg in the
reward), played as AgentBench's WebShop task plays it (THUDM/AgentBench d1e4a10,
src/server/tasks/webshop): `WebAgentTextEnv(observation_mode="text", human_goals=True)`, goal i =
session i, at most 20 rounds (configs/tasks/webshop.yaml), observations formatted as AgentBench
formats them. This is the setting Harness-R1 (arXiv 2608.02276) reports: 12,087 human goals in
WebShop's own order (goal seed 233), task indices 0-499 as the test set.

Splits are WebShop's own goal-index ranges: test = 0-499 (WebShop's and Harness-R1's test set),
selection = 500-1499 (WebShop's dev range), search = 1500 onwards (WebShop's train range). Harness-R1
draws its training and validation tasks from outside 0-499 as well, so its test list and our
search / selection are disjoint. Subtasks are the goal's product `category` (WebShop's five).
Instances are goal indices.

Actions are WebShop's own (AgentBench's tools map onto exactly these):
    search[<keywords>]     (search_action: use search functionality with specified keywords)
    click[<value>]         (click_action: click a button or link from the available actions)
or the tool call as JSON: {"name": "search_action", "arguments": {"keywords": "..."}}.
A reply with no such call uses up its round and is answered with AgentBench's message.

Products are held by one server process per node (mb/benches/webshop_server.py, run with the WebShop
env's python), started on first use and shared by every episode on the node; loading takes several
minutes and ~tens of GB of memory. One deviation from the code as released: the server seeds
`random` with 233 before loading, because WebShop draws product prices and each goal's price
ceiling from the unseeded global RNG, so without it goal i's instruction differs from run to run.

score   = WebShop's reward in [0, 1] (Harness-R1's "Score")
success = reward == 1 (Harness-R1's "Succ.")
"""
from __future__ import annotations

import fcntl
import functools
import json
import os
import re
import subprocess
import time
import urllib.request

from mb.core import TextEnv

BENCH = "webshop"
SUBTASKS = ["beauty", "electronics", "fashion", "food", "garden"]
DIMENSIONS = {"world": "yes", "hypotheses": "open", "observation": "web page text",
              "cost": "rounds", "stop": "purchase"}
RESPONDER = None
MAX_STEPS = 20                                      # AgentBench webshop.yaml `round`
_RANGES = {"test": (0, 500), "selection": (500, 1500), "search": (1500, None)}

# AgentBench's system prompt (task.py prompt_with_max_turn), verbatim.
SYSTEM_PROMPT = """
You are web shopping.
I will give you instructions about what to do.
You have to follow the instructions.
Every round I will give you an observation and a list of available actions,
you have to respond with calling a tool provided based on the state and instruction.
You can use search tool if search is available.
You can click one of the buttons in clickables.
If the action is not valid, perform nothing.
Keywords in search are up to you, but the value in click must be a value in the list of available actions.
Remember that your keywords in search should be carefully designed.
Your should first think about what to do, then call a tool correspondingly.
You should always use a tool, even if you have questions to confirm. You can use whatever tool is available and do not need permission from the user.
"""
TOOLS = """Tools (one call per reply, written on one line):
  search[<keywords>]
      Use search functionality with specified keywords.
  click[<value>]
      Click a button or link with a specified value. (value: the value to click from the list of available actions)"""
NO_TOOL = "No executable tool calls found! You should call a tool instead."     # AgentBench's text


def _data_dir():
    return os.path.join(os.environ.get("MBENCH_DATA", "."), "webshop")


def _run_dir():
    d = os.path.join("/tmp", os.environ.get("USER", "mb"), "mb_webshop")
    os.makedirs(d, exist_ok=True)
    return d


def _post(url, path, payload, timeout=600):
    req = urllib.request.Request(url + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _ping(url):
    try:
        with urllib.request.urlopen(url + "/ping", timeout=10) as r:
            return r.status == 200
    except Exception:
        return False


def _goals_index_path():
    return os.path.join(_data_dir(), "goals_index.json")


@functools.lru_cache(maxsize=None)
def _url():
    """URL of this node's server; starts it (under a file lock) if there is none."""
    if os.environ.get("MB_WEBSHOP_URL"):
        return os.environ["MB_WEBSHOP_URL"]
    d = _run_dir()
    port_file = os.path.join(d, "port")
    with open(os.path.join(d, "lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(port_file):
            url = f"http://127.0.0.1:{open(port_file).read().strip()}"
            if _ping(url):
                return url
            os.remove(port_file)
        py = os.environ.get("MB_WEBSHOP_PY") or os.path.join(
            os.path.dirname(os.environ.get("MB_VENV", "")), "webshop", "bin", "python")
        log = open(os.path.join(d, "server.log"), "a")
        proc = subprocess.Popen(
            [py, os.path.join(os.path.dirname(os.path.abspath(__file__)), "webshop_server.py"),
             "--webshop", os.path.join(_data_dir(), "WebShop"), "--port-file", port_file,
             "--goals-index", _goals_index_path()],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.time() + float(os.environ.get("MB_WEBSHOP_START_TIMEOUT", 3600))
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"WebShop server exited ({proc.returncode}); see {d}/server.log")
            if os.path.exists(port_file):
                url = f"http://127.0.0.1:{open(port_file).read().strip()}"
                if _ping(url):
                    return url
            time.sleep(2)
        raise RuntimeError(f"WebShop server not up after the timeout; see {d}/server.log")


@functools.lru_cache(maxsize=None)
def _goals():
    p = _goals_index_path()
    if not os.path.exists(p):
        _url()                       # the server writes the index once it has loaded the goals
    return json.load(open(p))


def instances(subtask, split, limit=None):
    g = _goals()
    lo, hi = _RANGES[split]
    out = [str(i) for i in range(lo, min(hi or g["n"], g["n"])) if g["category"][i] == subtask]
    return out[:limit] if limit else out


def parse_action(action):
    """WebShop action string ("search[...]" / "click[...]") from one reply line, or None."""
    a = (action or "").strip().strip("`").strip()
    if a.startswith("{"):
        try:
            call = json.loads(a)
            call = call.get("function", call)
            args = call.get("arguments", {})
            args = json.loads(args) if isinstance(args, str) else args
            v = list(args.values())[0]
            return {"search_action": f"search[{v}]", "click_action": f"click[{v}]"}.get(call.get("name"))
        except Exception:
            return None
    m = re.match(r"(search|click)\[(.*)\]$", a, re.S | re.I)
    return f"{m.group(1).lower()}[{m.group(2)}]" if m else None


class WebShopEnv(TextEnv):
    bench = BENCH
    max_steps = MAX_STEPS

    def __init__(self, subtask, instance, responder=None):
        super().__init__(subtask, instance)
        self._url = _url()
        r = _post(self._url, "/reset", {"idx": int(instance)})
        self._sid, self._avail = r["sid"], r["available_actions"]
        self.instructions = (SYSTEM_PROMPT.strip() + "\n\n" + TOOLS + "\n\n"
                             + f'The initial observation:\n{r["observation"]}\n\nAvailable Actions:\n{self._avail}')
        self.reward = 0.0
        self._goal = None

    def _act(self, action):
        a = parse_action(action)
        if a is None:
            return f"Observation:\n{NO_TOOL}\n\nAvailable Actions:\n{self._avail}"
        r = _post(self._url, "/step", {"sid": self._sid, "action": a})
        self._avail = r["available_actions"]
        if r["done"]:
            self.reward = float(r["reward"])
            self.done = True
            self.close()
        return f'Action: {a}\n\nObservation:\n{r["observation"]}\n\nAvailable Actions:\n{self._avail}'

    def _on_budget_exhausted(self):
        self.close()

    def close(self):
        if getattr(self, "_sid", None) is not None:
            try:
                _post(self._url, "/close", {"sid": self._sid}, timeout=30)
            except Exception:
                pass
            self._sid = None

    def __del__(self):
        self.close()

    def score(self):
        return self.reward

    def success(self):
        return self.reward == 1.0

    # ------------------------------------------------------------ smoke test only
    def _oracle_next(self):
        """Search the goal product's title, page to its ASIN, pick the goal's options, buy."""
        if self._goal is None:
            self._goal = _post(self._url, "/goal", {"sid": self._sid})
            self._searched, self._pages, self._picked = False, 0, set()
        g, clk = self._goal, self._avail["clickables"]
        if not self._searched and self._avail["has_search_bar"]:
            self._searched = True
            return f"search[{g['name']}]"
        asin = g["asin"].lower()
        if "buy now" in clk:
            opts = g["goal_options"].values() if isinstance(g["goal_options"], dict) else g["goal_options"]
            for o in opts:
                hit = [c for c in clk if c.lower() == str(o).lower() and c not in self._picked]
                if hit:
                    self._picked.add(hit[0])
                    return f"click[{hit[0]}]"
            return "click[buy now]"
        if asin in clk:
            return f"click[{asin}]"
        if "next >" in clk and self._pages < 4:
            self._pages += 1
            return "click[next >]"
        return None


def make(subtask, instance, responder=None):
    return WebShopEnv(subtask, instance, responder)
