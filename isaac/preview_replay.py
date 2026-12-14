"""Plot robot paths sampled from the written replay USDs (no Isaac needed).

Run (project venv):  .venv/bin/python isaac/preview_replay.py   → isaac/replays/preview.png
"""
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
from layout import Layout  # noqa: E402

L = Layout()
s = L.s
files = sorted((HERE / "replays").glob("*.samples.json"))
fig, axes = plt.subplots(1, len(files), figsize=(3.4 * len(files), 4.8), squeeze=False)
for ax, f in zip(axes[0], files):
    d = json.loads(f.read_text())
    sc, smp = d["scenario"], np.array(d["samples"])
    for _, (cx, cy), (sx, sy) in L.racks():
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="#e3d5b8"))
    for e in L.edges:
        (ax_, ay), (bx, by) = (L.node_xy(n) for n in L.edges[e]["nodes"])
        ax.plot([ax_, bx], [ay, by], color="0.8", lw=1)
    for e in sc["blocked_edges"]:
        ax.plot(*L.edge_mid(e), "s", color="tab:red", ms=7)
    sc_ = ax.scatter(smp[:, 1], smp[:, 2], c=smp[:, 0] / smp[:, 0].max(), cmap="viridis", s=4, zorder=3)
    ax.plot(*L.node_xy(sc["goal"]), "*", ms=16, color="gold", mec="k", zorder=4)
    ax.plot(*L.node_xy(sc["start"]), "s", ms=11, mfc="none", mec="tab:blue", mew=2, zorder=4)
    meta = json.loads((HERE / "replays" / "index.json").read_text())
    info = next(i for i in meta if i["file"] == f.name.replace(".samples.json", ".usda"))
    ax.set_title(f"{f.name.replace('.samples.json', '')}\n{info['n_actions']} actions, "
                 f"{'✓' if info['success'] else '✗'}, {info['seconds']:.0f} s", fontsize=8)
    ax.set(aspect="equal", xticks=[], yticks=[])
fig.colorbar(sc_, ax=axes[0].tolist(), label="progress through the run (start → end)", shrink=0.7)
fig.savefig(HERE / "replays" / "preview.png", dpi=100, bbox_inches="tight")
print(HERE / "replays" / "preview.png")
