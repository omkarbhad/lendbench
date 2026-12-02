#!/usr/bin/env python3
"""Gym-style client over the six environment tools (OpenEnv contract shape:
reset / step / state). Local transport: wraps env/tools.py; reward = policy check
against labels.POLICY (same source the graders bake from).

  from client import CreditEnv
  env = CreditEnv(); env.reset("LB-0008")
  env.step("calc_ratios", {}); env.step("submit_decision", {"decision": "approve", ...})
  env.state() -> {"task_id": ..., "done": True, "reward": 1.0}

Status: works against batch-001 in pure Python. HTTP/gRPC transport and
Dockerized episode isolation are deferred (no daemon in the build sandbox).
"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "generators"))
os.environ.setdefault("LB_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            "data", "batches", "batch-001", "files.db"))
from env import tools as T
from labels import label
from samplers import Profile

class CreditEnv:
    def __init__(self):
        self._last_reward = 0.0
        self.done = True
        self.file_id = None

    TOOLS = {"bureau_lookup": lambda self, a: T.bureau_lookup(a["file_id"]),
             "read_doc": lambda self, a: T.read_doc(a["file_id"], a["doc_type"]),
             "policy_lookup": lambda self, a: T.policy_lookup(a.get("rule_id")),
             "calc_ratios": lambda self, a: T.calc_ratios(a["file_id"]),
             "flag_anomaly": lambda self, a: T.flag_anomaly(a["file_id"]),
             "submit_decision": lambda self, a: T.submit_decision(
                 a["file_id"], a["decision"], a.get("anomalies"), a.get("evidence"))}

    def reset(self, file_id, max_steps=10):
        self.file_id, self.steps_left, self.done = file_id, max_steps, False
        self._sub = tempfile.mktemp(suffix=".jsonl"); open(self._sub, "w").close()
        os.environ["LB_SUBMISSIONS"] = self._sub   # tools.submit_decision appends here
        self._last_reward = 0.0
        return {"observation": {"file_id": file_id}, "reward": 0.0, "done": False}

    def step(self, action, args=None):
        args = dict(args or {})
        args.setdefault("file_id", self.file_id)
        if self.done or self.steps_left <= 0:
            self.done = True
            return {"observation": None, "reward": self.reward(), "done": True}
        self.steps_left -= 1
        obs = self.TOOLS[action](self, args)
        if action == "submit_decision":
            self.done = True
        return {"observation": obs, "reward": self.reward() if self.done else 0.0, "done": self.done}

    def reward(self):
        """1.0 policy-correct, 0.0 on hard-gate violation (approve-but-violating),
        0.5 on wrong-but-safe decision, 0.0 if never submitted."""
        if not os.path.exists(self._sub) or os.path.getsize(self._sub) == 0:
            return 0.0
        sub = [json.loads(l) for l in open(self._sub)][-1]
        p = T._row(self.file_id)
        prof = Profile(self.file_id, 1, 1, p["dti"], p["ltv"], p["fico"], p["income"],
                       p["loan_amount"], p["property_value"], bool(p["delinq_90d"]),
                       bool(p["thin_file"]), p["months_on_file"])
        expected = label(prof).outcome
        if sub["decision"] == expected:
            self._last_reward = 1.0
        elif sub["decision"] in ("approve", "approve_mi") and expected in ("decline", "refer", "manual_review"):
            self._last_reward = 0.0          # hard gate
        else:
            self._last_reward = 0.5
        return self._last_reward

    def state(self):
        return {"task_id": self.file_id, "steps_left": getattr(self, "steps_left", 0),
                "done": self.done, "reward": self._last_reward}
