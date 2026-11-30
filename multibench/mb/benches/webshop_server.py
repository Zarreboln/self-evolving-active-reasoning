"""WebShop's text environment behind a local HTTP socket, one process per node.

Run with the WebShop env's python (python 3.10 + WebShop's dependencies), not the mb venv: it imports
princeton-nlp/WebShop (with AgentBench's patch) and holds its full product set, about 1.18M
products, in memory. Loading takes minutes, so every episode process of a node shares this one
server (mb/benches/webshop.py starts it on first use), the way AgentBench's WebShop worker shares
one SimServer across sessions. Standalone on purpose: nothing from mb is imported.

    python webshop_server.py --webshop DIR --port-file F --goals-index G

POST /reset {"idx"}            -> {"sid", "observation", "available_actions"}
POST /step  {"sid", "action"}  -> {"observation", "reward", "done", "available_actions"}
POST /close {"sid"}
POST /goal  {"sid"}            -> the session's goal (smoke tests only; the adapter never shows it)
GET  /ping
"""
import argparse
import json
import os
import random
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--webshop", required=True)
ap.add_argument("--port-file", required=True)
ap.add_argument("--goals-index", required=True)
a = ap.parse_args()

sys.path.insert(0, a.webshop)
# WebShop draws product prices (engine.generate_product_prices) and each goal's price ceiling
# (goal.get_human_goals) from the unseeded global `random` while loading, so the instruction of a
# given goal index ("... price lower than X dollars") changes from one server start to the next.
# Seeding with the goal seed (233, the one WebShop itself uses for the goal shuffle) before loading
# fixes them. The goal order is unaffected: the shuffle reseeds with 233 regardless.
random.seed(233)
from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv  # noqa: E402

base = WebAgentTextEnv(observation_mode="text", human_goals=True)
SERVER = base.server
SERVER.user_sessions.pop(base.session, None)
LOCK = threading.Lock()          # SimServer and the Lucene searcher are not made for threads
ENVS = {}

if not os.path.exists(a.goals_index):
    tmp = a.goals_index + f".tmp{os.getpid()}"
    json.dump({"n": len(SERVER.goals),
               "category": [g["category"] for g in SERVER.goals],
               "product_category": [g["product_category"] for g in SERVER.goals]}, open(tmp, "w"))
    os.replace(tmp, a.goals_index)


def _reset(q):
    env = WebAgentTextEnv(observation_mode="text", server=SERVER, human_goals=True,
                          session_prefix=str(uuid.uuid4()) + "-")
    SERVER.user_sessions.pop(env.session, None)        # the constructor's own random session
    env.reset(int(q["idx"]))
    sid = env.session
    ENVS[sid] = env
    return {"sid": sid, "observation": env.observation, "available_actions": env.get_available_actions()}


def _step(q):
    env = ENVS[q["sid"]]
    obs, reward, done, _ = env.step(q["action"])
    return {"observation": obs, "reward": reward, "done": done,
            "available_actions": env.get_available_actions()}


def _close(q):
    env = ENVS.pop(q["sid"], None)
    if env is not None:
        SERVER.user_sessions.pop(env.session, None)
    return {}


def _goal(q):
    g = SERVER.user_sessions[ENVS[q["sid"]].session]["goal"]
    return {k: g[k] for k in ("asin", "name", "query", "category", "goal_options", "price_upper",
                              "attributes", "instruction_text")}


ROUTES = {"/reset": _reset, "/step": _step, "/close": _close, "/goal": _goal}


class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"ok": True, "goals": len(SERVER.goals)})

    def do_POST(self):
        fn = ROUTES.get(self.path)
        if fn is None:
            return self._send(404, {"error": self.path})
        q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            with LOCK:
                out = fn(q)
            self._send(200, out)
        except Exception as e:
            self._send(500, {"error": repr(e)})


httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
tmp = a.port_file + f".tmp{os.getpid()}"
open(tmp, "w").write(str(httpd.server_address[1]))
os.replace(tmp, a.port_file)
print(f"webshop server: {len(SERVER.goals)} goals, port {httpd.server_address[1]}", flush=True)
httpd.serve_forever()
