"""Check isaac/replay.py against warehouse_env on every exported test trajectory.

Run (project venv):  .venv/bin/python isaac/check_replay.py
Compares pose, sensor view and edge knowledge after every action.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import warehouse_env as W  # noqa: E402
from layout import EXPORT  # noqa: E402
from replay import Grid, timeline  # noqa: E402

g = Grid()
scen = {s["id"]: s for s in json.loads((EXPORT / "scenarios_test.json").read_text())}
n = bad = 0
with open(EXPORT / "trajectories_test.jsonl") as f:
    for line in f:
        r = json.loads(line)
        s = scen[r["scenario"]]
        memory = "current" not in r["method"]
        segs = timeline(s, r["actions"], memory, grid=g)
        env = W.WarehouseNavEnv(memory=memory)
        env.reset(options={"scenario": W.make_scenario(s["start"], s["goal"], s["heading"], s["blocked_edges"])})
        steps = [None] + r["actions"]
        ok = len(segs) == len(steps)
        for k, (seg, a) in enumerate(zip(segs, steps)):
            if a is not None:
                env.step(a)
            status = {e: ("open" if v == W.OPEN else "blocked") for e, v in enumerate(env.status) if v != W.UNKNOWN}
            ok &= seg[4] == (env.pos, env.heading) and list(seg[5]) == list(env.view) and seg[6] == status
            ok &= (seg[2] == "bump") == (a == 0 and r["rejected"].count(k - 1) == 1)
        n += 1
        bad += not ok
print(f"{'✓' if bad == 0 else '✗'} replay matches warehouse_env on {n - bad}/{n} trajectories (pose, view, knowledge every step)")
sys.exit(bad > 0)
