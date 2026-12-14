# Isaac Sim replay

Kinematic replay of the exported scenarios and DQN trajectories in Isaac Sim 6.0 (`/isaacsim`).
The robot pose is set directly (no wheel control).

| File | What | Run with |
|---|---|---|
| `layout.py` | Map → world geometry (racks, edge midpoints, camera window). No Isaac imports. | any Python |
| `scene.py` | Builds the USD scene: floor, lane tape, racks, tagged obstacles, goal, start pad, robot placeholder | Isaac Python |
| `build_scene.py` | One scenario → `out/<split><idx>/scene.usda`, `scene_manifest.json`, top-down RTX render | `/isaacsim/python.sh` |
| `compare_topdown.py` | Checks the scene against the notebook map and draws them side by side | `.venv/bin/python` |
| `replay.py` | Action list → timed segments (pose, sensor view, edge knowledge). No Isaac imports. | any Python |
| `check_replay.py` | Checks `replay.py` against `warehouse_env` on all 4500 test trajectories | `.venv/bin/python` |
| `write_replay_usd.py` | Scene + animated robot → self-contained `replays/*.usda`, then reopens and verifies each file | `/isaacsim/python.sh` |
| `preview_replay.py` | Plots the robot paths sampled from the USD files → `replays/preview.png` | `.venv/bin/python` |
| `render_replay.py` | Renders a replay USD to PNG frames / mp4 (untested here: no working renderer on this machine) | `/isaacsim/python.sh` |

```bash
/isaacsim/python.sh isaac/build_scene.py --split test --idx 0        # add --no-render to skip the screenshot
.venv/bin/python isaac/compare_topdown.py --split test --idx 0       # → isaac/out/test0/compare.png
```

World frame: x = aisle A→F, y = level 1→8, z up, meters; `world_xy = grid_xy × waypoint_spacing_m` (from `isaac_export/map.json`).

Tags: every prim has `warehouse:kind` and a semantic `class` label (floor, lane, rack, obstacle, goal, start, robot).
Obstacles also have `warehouse:edgeId` and `warehouse:edgeName` (e.g. `B1-B2`).

## Replays

`replays/` holds ready-to-render USD files for test #12 and test #0 (4 methods each; DQN seed 0):

```bash
/isaacsim/python.sh isaac/write_replay_usd.py --split test --idx 12            # more: --methods "DQN (memory)" --seed 1
/isaacsim/python.sh isaac/render_replay.py isaac/replays/test12_dqn_memory_s0.usda --camera follow
```

- Timeline: 30 fps; forward move 1 s, turn 0.5 s, rejected forward = short bump; final pose held 2 s.
- Floor overlays (notebook colors): gold = current view, green = seen open, red = seen blocked.
  Memory runs keep what they saw; current-view runs forget it.
- Cameras: `/World/TopDownCamera`, `/World/OverviewCamera`, `/World/Robot/FollowCamera`.
- Run info (method, seed, success, actions) is in `/World` customData and `replays/index.json`.
