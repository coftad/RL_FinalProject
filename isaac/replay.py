"""Turn an exported action list into a timed replay (plain Python, no Isaac imports).

Same rules as warehouse_env: forward / turn left / turn right, rejected forward keeps the pose,
the sensor looks straight ahead edge by edge until the first blocked edge or no edge.
"""
import json

from layout import EXPORT, Layout

FORWARD, LEFT, RIGHT = 0, 1, 2


class Grid:
    def __init__(self, layout=None):
        self.L = layout or Layout()
        self.by_grid = {tuple(n["grid"]): i for i, n in self.L.nodes.items()}
        self.edge_of = {tuple(sorted(e["nodes"])): i for i, e in self.L.edges.items()}
        self.dirs = {h["id"]: tuple(h["grid_dir"]) for h in self.L.m["headings"]}

    def ahead(self, node, heading):
        """(edge, next_node) in front of the robot, or (None, None) at a wall/shelf."""
        gx, gy = self.L.nodes[node]["grid"]
        dx, dy = self.dirs[heading]
        nxt = self.by_grid.get((gx + dx, gy + dy))
        e = self.edge_of.get(tuple(sorted((node, nxt)))) if nxt is not None else None
        return (e, nxt) if e is not None else (None, None)

    def sense(self, node, heading, blocked):
        view = []
        while True:
            e, nxt = self.ahead(node, heading)
            if e is None:
                return view
            view.append(e)
            if e in blocked:
                return view
            node = nxt


def timeline(scenario, actions, memory, sec_move=1.0, sec_turn=0.5, grid=None):
    """Segments [(t0, t1, kind, pose_before, pose_after, view, status)], status = {edge: 'open'|'blocked'}."""
    g = grid or Grid()
    blocked = set(scenario["blocked_edges"])
    node, heading = scenario["start"], scenario["heading"]

    def update(status):
        if not memory:
            status = {}
        view = g.sense(node, heading, blocked)
        status = {**status, **{e: "blocked" if e in blocked else "open" for e in view}}
        return view, status

    view, status = update({})
    segs = [(0.0, 0.0, "reset", (node, heading), (node, heading), view, status)]
    t = 0.0
    for a in actions:
        before = (node, heading)
        if a == FORWARD:
            e, nxt = g.ahead(node, heading)
            if e is None or e in blocked:
                kind, dt = "bump", sec_move
            else:
                kind, dt, node = "move", sec_move, nxt
        else:
            kind, dt = ("left", sec_turn) if a == LEFT else ("right", sec_turn)
            heading = (heading + (3 if a == LEFT else 1)) % 4
        view, status = update(status)
        segs.append((t, t + dt, kind, before, (node, heading), view, status))
        t += dt
        if node == scenario["goal"]:
            break
    return segs


def load_trajectory(split, idx, method, seed):
    with open(EXPORT / f"trajectories_{split}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["scenario"] == idx and r["method"] == method and r["seed"] == seed:
                return r
    raise KeyError(f"no trajectory for {split} #{idx} {method} seed {seed}")
