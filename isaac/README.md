# Isaac Sim replay

Kinematic replay of the exported scenarios and DQN trajectories in Isaac Sim 6.0 (`/isaacsim`).
The robot pose is set directly (no wheel control).

| File | What | Run with |
|---|---|---|
| `layout.py` | Map → world geometry (racks, edge midpoints, camera window). No Isaac imports. | any Python |
| `scene.py` | Builds the USD scene: floor, lane tape, racks, tagged obstacles, goal, start pad, robot placeholder | Isaac Python |
| `build_scene.py` | One scenario → `out/<split><idx>/scene.usda`, `scene_manifest.json`, top-down RTX render | `/isaacsim/python.sh` |
| `compare_topdown.py` | Checks the scene against the notebook map and draws them side by side | `.venv/bin/python` |

```bash
/isaacsim/python.sh isaac/build_scene.py --split test --idx 0        # add --no-render to skip the screenshot
.venv/bin/python isaac/compare_topdown.py --split test --idx 0       # → isaac/out/test0/compare.png
```

World frame: x = aisle A→F, y = level 1→8, z up, meters; `world_xy = grid_xy × waypoint_spacing_m` (from `isaac_export/map.json`).

Tags: every prim has `warehouse:kind` and a semantic `class` label (floor, lane, rack, obstacle, goal, start, robot).
Obstacles also have `warehouse:edgeId` and `warehouse:edgeName` (e.g. `B1-B2`).
