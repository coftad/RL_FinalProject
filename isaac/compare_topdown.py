"""Compare the Isaac scene with the notebook map for the same scenario.

Run (project venv):  .venv/bin/python isaac/compare_topdown.py --split test --idx 0
Needs isaac/out/<split><idx>/scene_manifest.json from build_scene.py.
If topdown_rgb.png / topdown_seg.npz exist (RTX render), they are checked and shown too.
Writes isaac/out/<split><idx>/compare.png and prints a check table.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import warehouse_env as W  # noqa: E402
from layout import RACK_SPANS, RACK_X, Layout  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--split", default="test")
p.add_argument("--idx", type=int, default=0)
args = p.parse_args()
out = HERE / "out" / f"{args.split}{args.idx}"
man = json.loads((out / "scene_manifest.json").read_text())
sc = man["scenario"]
L = Layout()
s = L.s
prims = man["prims"]
by_kind = {}
for q in prims:
    by_kind.setdefault(q["kind"], []).append(q)


def center(q):
    return (q["min"][0] + q["max"][0]) / 2, (q["min"][1] + q["max"][1]) / 2


def close(a, b, tol=1e-4):
    return all(abs(x - y) < tol for x, y in zip(a, b))


def seg_intersects_box(p0, p1, lo, hi, n=200):
    pts = np.linspace(p0, p1, n)
    return bool(np.any((pts[:, 0] > lo[0]) & (pts[:, 0] < hi[0]) & (pts[:, 1] > lo[1]) & (pts[:, 1] < hi[1])))


checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


# --- scene vs scenario ---
obs = by_kind.get("obstacle", [])
check(f"{len(sc['blocked_edges'])} obstacles, one per blocked edge",
      sorted(q["edgeId"] for q in obs) == sorted(sc["blocked_edges"]))
check("each obstacle centered on its edge midpoint", all(close(center(q), L.edge_mid(q["edgeId"])) for q in obs))
check("obstacle edge names match map.json",
      all(q["edgeName"] == "-".join(L.edges[q["edgeId"]]["names"]) for q in obs))
racks = by_kind.get("rack", [])
check("10 racks (5 between-aisle columns × 2 spans)", len(racks) == 10)
check("rack footprints match notebook layout",
      all(close((q["min"][0], q["min"][1], q["max"][0], q["max"][1]),
                (c[0] - z[0] / 2, c[1] - z[1] / 2, c[0] + z[0] / 2, c[1] + z[1] / 2), 1e-3)
          for q, (_, c, z) in zip(sorted(racks, key=lambda q: q["path"]), sorted(L.racks()))))
check("no rack overlaps any edge (aisles and cross-aisle gaps clear)",
      not any(seg_intersects_box(np.array(L.node_xy(a)), np.array(L.node_xy(b)), r["min"], r["max"])
              for e in L.edges.values() for a, b in [e["nodes"]] for r in racks))
check("57 floor lanes, one per edge", sorted(q["edgeId"] for q in by_kind.get("lane", [])) == list(range(57)))
check("goal marker at goal node", close(center(by_kind["goal"][0]), L.node_xy(sc["goal"])))
check("start pad at start node", close(center(by_kind["start"][0]), L.node_xy(sc["start"])))
pose = by_kind["robot"][0]["pose"]
check(f"robot at start node facing {sc['heading_name']} (yaw {L.yaw[sc['heading']]}°)",
      close((pose["x"], pose["y"]), L.node_xy(sc["start"])) and abs(pose["yaw_deg"] - L.yaw[sc["heading"]]) < 1e-6)
check("every tagged prim has semantic label = kind", all(q["labels"] == [q["kind"]] for q in prims))

# --- scene vs notebook environment ---
scen = W.make_scenario(sc["start"], sc["goal"], sc["heading"], sc["blocked_edges"])
check("same oracle length as notebook env", scen.oracle_actions == sc["oracle_actions"])
check("map.json edges == warehouse_env.EDGES", [tuple(e["nodes"]) for e in L.m["edges"]] == [tuple(e) for e in W.EDGES])

# --- RTX screenshot (if rendered) ---
rgb_path, seg_path = out / "topdown_rgb.png", out / "topdown_seg.npz"
have_render = rgb_path.exists() and seg_path.exists()
if have_render:
    meta = json.loads((out / "topdown_meta.json").read_text())
    v, ids = meta["view"], np.load(seg_path)["ids"]
    lab = {int(k): val for k, val in meta["labels"].items()}

    def label_at(x, y):
        c, r = Layout.to_px(v, x, y)
        return lab.get(int(ids[int(r), int(c)]), "")
    blocked = set(sc["blocked_edges"])
    check("screenshot: obstacle at every blocked-edge midpoint", all(label_at(*L.edge_mid(e)) == "obstacle" for e in blocked))
    check("screenshot: open edges show lane, not obstacle/rack",
          all(label_at(*L.edge_mid(e)) == "lane" for e in L.edges if e not in blocked))
    check("screenshot: rack at every rack center", all(label_at(*c) == "rack" for _, c, _ in L.racks()))
    check("screenshot: goal and robot where expected",
          label_at(*L.node_xy(sc["goal"])) == "goal" and label_at(*L.node_xy(sc["start"])) == "robot")

# --- figure: notebook map | USD geometry | RTX screenshot ---
ncol = 3 if have_render else 2
fig, axes = plt.subplots(1, ncol, figsize=(5.2 * ncol, 6.6))

ax = axes[0]  # notebook style (grid units), same drawing rules as draw_warehouse()
for x in range(W.N_AISLES - 1):
    for y0, y1 in RACK_SPANS:
        ax.add_patch(Rectangle((x + RACK_X[0], y0), RACK_X[1] - RACK_X[0], y1 - y0, color="#e3d5b8", zorder=0))
for i, (a, b) in enumerate(W.EDGES):
    (ax_, ay), (bx, by) = W.node_xy(a), W.node_xy(b)
    ax.plot([ax_, bx], [ay, by], color="0.75", lw=1.5, zorder=2)
    if i in scen.blocked:
        ax.plot([ax_, bx], [ay, by], color="tab:red", lw=2, ls=":", zorder=3)
        ax.plot((ax_ + bx) / 2, (ay + by) / 2, "x", color="tab:red", ms=9, zorder=3)
gx, gy = W.node_xy(scen.goal)
sx, sy = W.node_xy(scen.start)
ax.plot(sx, sy, "s", ms=14, mfc="none", mec="tab:blue", mew=2, zorder=4)
ax.plot(gx, gy, "*", ms=22, color="gold", mec="k", zorder=6)
ax.plot(sx, sy, marker=(3, 0, -90 * scen.heading), ms=16, color="tab:blue", mec="k", zorder=7)
ax.set(xlim=(-0.6, W.N_AISLES - 0.4), ylim=(-0.6, W.N_LEVELS - 0.4), aspect="equal",
       title="Notebook map (grid units)")
ax.set_xticks(range(W.N_AISLES), list("ABCDEF"))
ax.set_yticks(range(W.N_LEVELS), range(1, W.N_LEVELS + 1))

ax = axes[1]  # footprints read back from the USD stage (meters)
style = {"floor": dict(color="0.85"), "lane": dict(color="0.65"), "rack": dict(color="#e3d5b8", ec="#1f3f99"),
         "obstacle": dict(color="tab:red"), "start": dict(color="none", ec="tab:blue", lw=2),
         "goal": dict(color="gold", ec="k"), "robot": dict(color="0.15")}
order = ["floor", "lane", "rack", "start", "goal", "obstacle", "robot"]
for q in sorted(prims, key=lambda q: order.index(q["kind"])):
    lo, hi = q["min"], q["max"]
    if q["kind"] == "goal":
        ax.add_patch(plt.Circle(center(q), 0.5, **style["goal"], zorder=5))
        continue
    ax.add_patch(Rectangle(lo[:2], hi[0] - lo[0], hi[1] - lo[1], zorder=order.index(q["kind"]), **style[q["kind"]]))
yaw = np.radians(pose["yaw_deg"])
ax.arrow(pose["x"], pose["y"], 0.9 * np.cos(yaw), 0.9 * np.sin(yaw), width=0.12, color="tab:cyan", zorder=9)
ax.set(xlim=(man["view"]["x0"], man["view"]["x1"]), ylim=(man["view"]["y0"], man["view"]["y1"]), aspect="equal",
       title=f"Isaac USD scene, top-down footprints (m, spacing {s} m)")
ax.set_xticks([i * s for i in range(W.N_AISLES)], [f"{'ABCDEF'[i]}\n{i * s:.0f}" for i in range(W.N_AISLES)])
ax.set_yticks([j * s for j in range(W.N_LEVELS)], [f"{j + 1}  {j * s:.0f}" for j in range(W.N_LEVELS)])

if have_render:
    ax = axes[2]
    img = plt.imread(rgb_path)
    v = man["view"]
    ax.imshow(img, extent=(v["x0"], v["x1"], v["y0"], v["y1"]))
    nxy = np.array([L.node_xy(n) for n in L.nodes])
    ax.scatter(nxy[:, 0], nxy[:, 1], s=6, color="cyan")
    ax.set(title="RTX top-down screenshot (+ node grid)", aspect="equal")

fig.suptitle(f"{args.split} #{args.idx}: start {sc['start_name']} facing {sc['heading_name']}, goal {sc['goal_name']}, "
             f"blocked {', '.join(q['edgeName'] for q in sorted(obs, key=lambda q: q['edgeId']))}")
plt.tight_layout()
fig.savefig(out / "compare.png", dpi=110, bbox_inches="tight")

w = max(len(n) for n, _ in checks)
for n, ok in checks:
    print(f"{'✓' if ok else '✗'} {n:<{w}}")
print(f"{sum(ok for _, ok in checks)}/{len(checks)} checks pass; RTX screenshot {'checked' if have_render else 'not available'}")
print(f"figure: {out / 'compare.png'}")
sys.exit(0 if all(ok for _, ok in checks) else 1)
