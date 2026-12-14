"""Scene layout from isaac_export/ (plain Python, no Isaac imports).

World frame: x = aisle direction A→F, y = level 1→8, z up, meters.
world_xy = grid_xy * waypoint_spacing_m.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "isaac_export"

# Same proportions as the notebook map (grid units)
RACK_X = (0.2, 0.8)                     # rack between aisle i and i+1 covers x in i + RACK_X
RACK_SPANS = [(0.3, 2.7), (3.3, 6.7)]   # gaps at cross-aisle levels 1, 4, 8
VIEW_X = (-0.6, 5.6)                    # notebook axis limits (grid units)
VIEW_Y = (-0.6, 7.6)

RACK_HEIGHT = 2.4
RACK_LEVELS = (0.15, 0.85, 1.55, 2.25)  # shelf board heights
OBSTACLE_SIZE = (0.9, 0.9, 1.2)         # x, y, z (m); centered on the blocked edge
GOAL_RADIUS = 0.5


def load_map():
    return json.loads((EXPORT / "map.json").read_text())


def load_scenario(split="test", idx=0):
    return json.loads((EXPORT / f"scenarios_{split}.json").read_text())[idx]


class Layout:
    def __init__(self, m=None):
        self.m = m or load_map()
        self.s = self.m["waypoint_spacing_m"]
        self.nodes = {n["id"]: n for n in self.m["nodes"]}
        self.edges = {e["id"]: e for e in self.m["edges"]}
        self.yaw = {h["id"]: h["yaw_deg"] for h in self.m["headings"]}

    def node_xy(self, n):
        gx, gy = self.nodes[n]["grid"]
        return gx * self.s, gy * self.s

    def edge_mid(self, e):
        (ax, ay), (bx, by) = (self.node_xy(n) for n in self.edges[e]["nodes"])
        return (ax + bx) / 2, (ay + by) / 2

    def edge_vertical(self, e):
        a, b = self.edges[e]["nodes"]
        return self.nodes[a]["grid"][0] == self.nodes[b]["grid"][0]

    def racks(self):
        """(name, center_xy, size_xy) for every rack block."""
        out = []
        for i in range(self.m["aisles"] - 1):
            for j, (y0, y1) in enumerate(RACK_SPANS):
                x0, x1 = i + RACK_X[0], i + RACK_X[1]
                out.append((f"rack_{'ABCDEF'[i]}{'ABCDEF'[i + 1]}_{j}",
                            ((x0 + x1) / 2 * self.s, (y0 + y1) / 2 * self.s),
                            ((x1 - x0) * self.s, (y1 - y0) * self.s)))
        return out

    def view(self, px_per_m=40):
        """Top-down image window matching the notebook axes: world bounds and pixel size."""
        x0, x1 = VIEW_X[0] * self.s, VIEW_X[1] * self.s
        y0, y1 = VIEW_Y[0] * self.s, VIEW_Y[1] * self.s
        return dict(x0=x0, x1=x1, y0=y0, y1=y1,
                    width=int(round((x1 - x0) * px_per_m)), height=int(round((y1 - y0) * px_per_m)))

    @staticmethod
    def to_px(v, x, y):
        """World (x, y) → image (col, row) for a top-down view dict."""
        col = (x - v["x0"]) / (v["x1"] - v["x0"]) * v["width"]
        row = (v["y1"] - y) / (v["y1"] - v["y0"]) * v["height"]
        return col, row
