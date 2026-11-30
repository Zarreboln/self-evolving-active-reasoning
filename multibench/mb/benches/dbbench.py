"""DBBench (AgentBench), one subtask per official question type, on MySQL 8 as AgentBench runs it.

Source: AgentBench's function-calling release (THUDM/AgentBench d1e4a10, src/server/tasks/dbbench),
the version Harness-R1 (arXiv 2608.02276) evaluates: tools `execute_sql` / `commit_final_answer`,
at most 15 rounds (configs/tasks/dbbench.yaml), each task's table created fresh in its own MySQL
database with every column TEXT, scoring by AgentBench's DBResultProcessor (vendored unchanged in
mb/vendor/agentbench_dbbench): a SELECT-type answer is compared with the label, an INSERT / UPDATE
task by the MD5 of the table after the agent's statements against the stored `answer_md5`.

Splits. test = data/dbbench/standard.jsonl, the 300-task standard set Harness-R1 reports (AgentBench's
dbbench-std). search / selection = the 4,803-task training pool (db_out_new.jsonl, AgentBench's
dbbench-env_train; Harness-R1's "4,803 available training tasks"), split 70/30 on a hash of the
task's own `index`. Training tasks whose question and table coincide with a standard task are
dropped (see _overlap), and so are those whose gold solution cannot be played as released (table
not loadable into MySQL, gold statement not reproducing answer_md5, or an INSERT / UPDATE
that committing with no statement already solves; listed once by
`python -m mb.benches.dbbench audit` in $MBENCH_DATA/dbbench/train_unusable.json). The 300 test
tasks are kept as released. The training pool's 1,290 generic `SELECT` tasks have no test counterpart
and are not a subtask here. Instances are "std/<line>" and "train/<line>".

Actions (one line, as AgentBench's prompt asks of SQL):
    execute_sql: <one SQL statement>
    commit_final_answer: ["answer 1", "answer 2"]        (a JSON list; anything else is one answer)
or the tool call itself as JSON: {"name": "execute_sql", "arguments": {"query": "..."}}.
The observation after execute_sql is AgentBench's: str() of the fetched rows, or the error text,
cut at 800 characters. A reply with no tool call uses up its round, as in AgentBench.

MySQL. AgentBench runs `mysql:8` in docker. Here the same image (docker://mysql:8.4.7, pulled to a SIF
by mb/official/setup_webshop_dbbench.sh) runs under apptainer as the user, one server per node,
started on first use and listening only on a unix socket in /tmp/$USER (no root, no TCP port).
Set MB_MYSQL_SOCKET to use a server that is already running instead. The client is
mysql-connector-python, AgentBench's, pure-Python mode as AgentBench's asyncio client is.

Checked on ORCD (2026-11-29): the gold solution scores 299/300 on the test set (std/225's stored
answer_md5 does not match its own gold UPDATE: a data error, the same under AgentBench) and every
sampled search / selection task; a do-nothing or wrong commit scores 0 on all of them.

score = success = AgentBench's is_correct
"""
from __future__ import annotations

import fcntl
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid

from mb.core import TextEnv
from mb.vendor.agentbench_dbbench.result_processor import DBResultProcessor

BENCH = "dbbench"
SUBTASKS = ["other", "counting", "comparison", "ranking",
            "aggregation-SUM", "aggregation-MIN", "aggregation-MAX", "aggregation-AVG",
            "INSERT", "UPDATE"]
DIMENSIONS = {"world": "no", "hypotheses": "structured", "observation": "query result",
              "cost": "rounds, mutations irreversible", "stop": "commit"}
RESPONDER = None
MAX_STEPS = 15                       # AgentBench dbbench.yaml max_round
_MUTATING = ("INSERT", "DELETE", "UPDATE")
_SELECTION_SHARE = 0.3

# AgentBench's system prompt (task.py SYSTEM_PROMPT), verbatim.
SYSTEM_PROMPT = """I will ask you a question, then you should help me operate a MySQL database with SQL to answer the question.
You have to explain the problem and your solution to me and write down your thoughts.
After thinking and explaining thoroughly, every round you can choose to operate or to answer with the two specific tools provided.
If you should execute a SQL query, use the `execute_sql` function, Your SQL should be in one line.
Every time you can only execute one SQL statement. I will only execute the statement in the first SQL code block. Every time you write a SQL, I will execute it for you and give you the output.
If you are done operating, and you want to commit your final answer, then use the `commit_final_answer` function.
DO NOT use this tool unless you are sure about your answer. I expect an accurate and correct answer.
Your answer should be accurate. Your answer must be exactly the same as the correct answer.
If the question is about modifying the database, then after done operation, your answer field can be anything.
If your response cannot match any pattern I mentioned earlier, you will be judged as FAIL immediately.
You should always use the tools provided to submit your answer. Be careful not to write it in the content field.
Your input will be raw MySQL response, you have to deal with it by yourself."""

# The two tools of dbbench.yaml, stated in text because the episode is played in text.
TOOLS = """Tools (one call per reply, written on one line):
  execute_sql: <query>
      Executes a given SQL statement on the database and returns the result. (query: the SQL query to be executed)
  commit_final_answer: ["<answer>", ...]
      Commits the final answer after all operations are completed. (answers: the list of final answers to commit)"""

NO_TOOL = "Internal error: No tool calls found despite finish reason."      # AgentBench's text
BAD_TOOL = "Invalid function call. Please call a tool instead."


def _data_dir():
    return os.path.join(os.environ.get("MBENCH_DATA", "."), "dbbench")


@functools.lru_cache(maxsize=None)
def _file(name):
    return [json.loads(l) for l in open(os.path.join(_data_dir(), name)) if l.strip()]


def _key(e):
    t = e["table"] if isinstance(e["table"], list) else [e["table"]]
    return (e["description"].strip().lower(), json.dumps(t, sort_keys=True))


@functools.lru_cache(maxsize=None)
def _overlap():
    """Line numbers of training tasks identical (question and table) to a standard task."""
    std = {_key(e) for e in _file("standard.jsonl")}
    return frozenset(i for i, e in enumerate(_file("db_out_new.jsonl")) if _key(e) in std)


def _train_split(e):
    h = int(hashlib.md5(f"dbbench/{e['index']}".encode()).hexdigest(), 16) % 1000 / 1000
    return "selection" if h < _SELECTION_SHARE else "search"


def _unusable_path():
    return os.path.join(_data_dir(), "train_unusable.json")


@functools.lru_cache(maxsize=None)
def _unusable():
    """Training tasks that cannot be played as released, from `python -m mb.benches.dbbench audit`."""
    p = _unusable_path()
    return frozenset(json.load(open(p))["lines"]) if os.path.exists(p) else frozenset()


@functools.lru_cache(maxsize=None)
def _index():
    out = {(s, t): [] for s in ("search", "selection", "test") for t in SUBTASKS}
    for i, e in enumerate(_file("standard.jsonl")):
        out[("test", e["type"][0])].append(f"std/{i}")
    skip = _overlap() | _unusable()
    for i, e in enumerate(_file("db_out_new.jsonl")):
        if i not in skip and e["type"][0] in SUBTASKS:
            out[(_train_split(e), e["type"][0])].append(f"train/{i}")
    return out


def instances(subtask, split, limit=None):
    out = _index()[(split, subtask)]
    return out[:limit] if limit else list(out)


def _entry(instance):
    src, i = instance.split("/")
    return _file({"std": "standard.jsonl", "train": "db_out_new.jsonl"}[src])[int(i)]


# ------------------------------------------------------------------ the per-node MySQL server
def _mysql_connector():
    try:
        import mysql.connector as mc
    except ImportError:          # kept out of the shared venv; see setup_webshop_dbbench.sh
        extra = os.environ.get("MB_EXTRA_SITE") or os.path.join(
            os.path.dirname(os.environ.get("MB_VENV", "")), "mb_extra")
        sys.path.append(extra)
        import mysql.connector as mc
    return mc


def _sif():
    return os.environ.get("MB_MYSQL_SIF") or os.path.join(_data_dir(), "mysql_8.4.7.sif")


def _run_dir():
    return os.path.join("/tmp", os.environ.get("USER", "mb"), "mb_mysql")


def _connect(socket, database=None):
    mc = _mysql_connector()
    return mc.connect(unix_socket=socket, user="root", password="", database=database,
                      use_pure=True, connection_timeout=10, autocommit=False)


def _alive(socket):
    try:
        _connect(socket).close()
        return True
    except Exception:
        return False


@functools.lru_cache(maxsize=None)
def _socket():
    """Path of a running server's socket; starts one (under a file lock) if this node has none."""
    if os.environ.get("MB_MYSQL_SOCKET"):
        return os.environ["MB_MYSQL_SOCKET"]
    d = _run_dir()
    os.makedirs(d, exist_ok=True)
    sock = os.path.join(d, "mysqld.sock")
    with open(os.path.join(d, "lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if _alive(sock):
            return sock
        data = os.path.join(d, "data")
        app = os.environ.get("MB_APPTAINER") or shutil.which("apptainer")
        if not app:
            raise RuntimeError("DBBench needs apptainer on PATH (ORCD compute nodes: `module load "
                               "apptainer`) or MB_APPTAINER, or a running server in MB_MYSQL_SOCKET")
        base = [app, "-s", "exec", "--containall", "--bind", f"{d}:{d}", _sif(), "mysqld",
                "--no-defaults", f"--datadir={data}"]
        if not os.path.isdir(os.path.join(data, "mysql")):
            subprocess.run(base + ["--initialize-insecure", f"--log-error={d}/init.err"], check=True)
        # AgentBench's server flags that bear on behaviour (connections, timeouts); the buffer and
        # log sizes there are throughput tuning for a 32-way docker host and are left at defaults.
        subprocess.Popen(base + [f"--socket={sock}", f"--pid-file={d}/mysqld.pid", f"--tmpdir={d}",
                                 "--skip-networking", "--mysqlx=OFF", "--skip-name-resolve",
                                 "--max_connections=2000", "--wait_timeout=600",
                                 "--interactive_timeout=600", "--connect_timeout=10",
                                 "--innodb_flush_log_at_trx_commit=0",
                                 f"--log-error={d}/mysqld.err"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
        for _ in range(240):
            if _alive(sock):
                return sock
            time.sleep(0.5)
        raise RuntimeError(f"MySQL did not start; see {d}/mysqld.err")


def _build_init_sql(entry):
    """AgentBench's DBBenchTask._build_init_sql, verbatim."""
    tables = entry["table"] if isinstance(entry["table"], list) else [entry["table"]]
    final_sql = []
    for table in tables:
        name = table["table_name"]
        columns = ",".join([f"`{c['name']}` TEXT" for c in table["table_info"]["columns"]])
        column_names = ",".join([f"`{c['name']}`" for c in table["table_info"]["columns"]])
        items = []
        items_data = ()
        for row in table["table_info"]["rows"]:
            item = "(" + ",".join(["%s"] * len(row)) + ")"
            items_data += tuple(str(col) for col in row)
            items.append(item)
        items_str = ",".join(items)
        final_sql.append(f'CREATE TABLE IF NOT EXISTS `{name}` ({columns})')
        final_sql.append((f'INSERT INTO `{name}` ({column_names}) VALUES {items_str}', items_data))
    return final_sql


class _Database:
    """AgentBench's MySQLDatabase (interaction.py), synchronous: one fresh database per episode."""

    def __init__(self, entry):
        sock = _socket()
        self.name = f"dbbench_{uuid.uuid4().hex}"
        c = _connect(sock)
        with c.cursor() as cur:
            cur.execute(f"CREATE DATABASE {self.name}")
        c.close()
        self.conn = _connect(sock, self.name)
        try:
            with self.conn.cursor() as cur:
                for item in _build_init_sql(entry):
                    q, data = (item, ()) if isinstance(item, str) else item
                    if q.strip():
                        cur.execute(q, data)
            self.conn.commit()
        except Exception:
            self.delete()
            raise

    def execute(self, sql, data=()):
        try:
            with self.conn.cursor() as cur:
                results = []
                cur.execute(sql, data)
                if cur.with_rows:
                    results.extend(cur.fetchall())
                result_str = str(results)
            self.conn.commit()
        except Exception as e:
            result_str = str(e)
            try:
                self.conn.rollback()
            except Exception:
                pass
        if len(result_str) > 800:
            result_str = result_str[:800] + "[TRUNCATED]"
        return result_str

    def delete(self):
        try:
            with self.conn.cursor() as cur:
                cur.execute(f"DROP DATABASE IF EXISTS {self.name}")
            self.conn.commit()
            self.conn.close()
        except Exception:
            pass


def parse_action(action):
    """(tool, argument) from one reply line, or (None, None)."""
    a = (action or "").strip().strip("`").strip()
    if a.startswith("{"):
        try:
            call = json.loads(a)
            call = call.get("function", call)
            args = call.get("arguments", {})
            args = json.loads(args) if isinstance(args, str) else args
            vals = list(args.values()) if isinstance(args, dict) else []
            return call.get("name"), (vals[0] if vals else None)
        except Exception:
            return None, None
    m = re.match(r"(execute_sql|commit_final_answer)\s*:\s*(.*?)\s*$", a, re.S)
    if not m:
        return None, None
    tool, arg = m.group(1), m.group(2)
    if tool == "commit_final_answer":
        try:
            v = json.loads(arg)
            arg = v if isinstance(v, list) else [v]
        except Exception:
            arg = [arg]
    return tool, arg


class DBBenchEnv(TextEnv):
    bench = BENCH
    max_steps = MAX_STEPS

    def __init__(self, subtask, instance, responder=None):
        super().__init__(subtask, instance)
        self._e = _entry(instance)
        self._type = self._e["type"][0]
        self._truth = self._e["answer_md5"] if self._type in _MUTATING else self._e["label"]
        self._db = _Database(self._e)
        user = ""
        if self._e.get("evidence"):
            user += "Evidence about the question: " + self._e["evidence"] + "\n"
        if self._e.get("add_description"):
            user += "Additional table information about the question: " + self._e["add_description"] + "\n"
        user += "Question: " + self._e["description"] + "\n"
        self.instructions = SYSTEM_PROMPT + "\n\n" + TOOLS + "\n\n" + user
        self._correct = False
        self.answer = None

    def _act(self, action):
        tool, arg = parse_action(action)
        if tool is None:
            return NO_TOOL
        if tool == "execute_sql":
            return self._db.execute(arg if isinstance(arg, str) else str(arg)) or "No response from database."
        if tool == "commit_final_answer":
            self.answer = arg
            if self._type in _MUTATING:
                got = DBResultProcessor.calculate_tables_hash(self._db.execute, self._e)
            else:
                got = arg
            self._correct = bool(DBResultProcessor.compare_results(got, self._truth, self._type))
            self.done = True
            self.close()
            return "Your answer has been committed."
        return BAD_TOOL

    def _on_budget_exhausted(self):
        self.close()

    def close(self):
        if getattr(self, "_db", None) is not None:
            self._db.delete()
            self._db = None

    def __del__(self):
        self.close()

    def score(self):
        return 1.0 if self._correct else 0.0

    def success(self):
        return self._correct

    def result(self):
        return {**super().result(), "type": self._type}

    def _oracle_plan(self):
        e = self._e
        if self._type in _MUTATING:            # the gold statement, then any answer
            gold = e["label"][0] if e.get("label") else e["sql"]["query"]   # training rows keep it in sql
            return [f"execute_sql: {gold}", "commit_final_answer: []"]
        t = e["table"] if isinstance(e["table"], dict) else e["table"][0]
        return [f"execute_sql: SELECT COUNT(*) FROM `{t['table_name']}`",
                "commit_final_answer: " + json.dumps(e["label"])]


def make(subtask, instance, responder=None):
    return DBBenchEnv(subtask, instance, responder)


def audit():
    """Play the gold solution (and, for INSERT / UPDATE, a do-nothing commit) of every training task.

    Some training tasks cannot be loaded into MySQL as released (an empty column name, or one over
    MySQL's 64-character limit, which AgentBench's own worker also fails on); for some the gold
    statement does not reproduce the stored answer_md5; and for some INSERT / UPDATE tasks the
    stored hash is that of the untouched table, so committing without doing anything solves them.
    None is a usable training signal, so all are left out of search / selection. The test set is
    left as released (on it the gold solution scores 299/300 and the do-nothing commit 0/200)."""
    bad = {}
    for i, e in enumerate(_file("db_out_new.jsonl")):
        if e["type"][0] not in SUBTASKS:
            continue
        try:
            env = make(e["type"][0], f"train/{i}")
            while not env.done:
                a = env._oracle_next()
                if a is None:
                    break
                env.act(a)
            if not env.success():
                bad[i] = "gold solution scores 0"
            env.close()
            if e["type"][0] in _MUTATING and i not in bad:
                env = make(e["type"][0], f"train/{i}")
                env.act("commit_final_answer: []")
                if env.success():
                    bad[i] = "solved by committing without changing the table"
        except Exception as ex:
            bad[i] = f"cannot load: {str(ex)[:120]}"
    json.dump({"lines": sorted(bad), "why": {str(k): v for k, v in sorted(bad.items())}},
              open(_unusable_path(), "w"), indent=0)
    print(f"{len(bad)} unusable training tasks -> {_unusable_path()}")


if __name__ == "__main__":
    if sys.argv[1:] == ["audit"]:
        audit()
