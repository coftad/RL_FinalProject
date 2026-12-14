"""Write a self-contained animated USD: scene + kinematic robot replaying one exported trajectory.

Run:  /isaacsim/python.sh isaac/write_replay_usd.py --split test --idx 12
      (default: the 4 non-oracle methods, DQN seed 0; one file per method)
Out:  isaac/replays/<split><idx>_<method>_s<seed>.usda (+ .samples.json, index.json)

Robot pose is time-sampled (no physics): forward = 1 s, turn = 0.5 s, rejected forward = short bump.
Floor overlays (time-sampled visibility) use the notebook colors:
gold = current view, green = seen open, red = seen blocked. Memory runs keep what they saw; current-view runs forget.
Cameras: /World/TopDownCamera, /World/OverviewCamera, /World/Robot/FollowCamera.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

p = argparse.ArgumentParser()
p.add_argument("--split", default="test")
p.add_argument("--idx", type=int, default=12)
p.add_argument("--methods", nargs="+",
               default=["DQN (memory)", "DQN (current view)", "Replan (memory)", "Replan (current view)"])
p.add_argument("--seed", type=int, default=0, help="DQN seed (baselines use -1)")
p.add_argument("--sec-move", type=float, default=1.0)
p.add_argument("--sec-turn", type=float, default=0.5)
p.add_argument("--fps", type=int, default=30)
p.add_argument("--hold", type=float, default=2.0, help="seconds to hold the final pose")
p.add_argument("--out", default=str(HERE / "replays"))
args = p.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom  # noqa: E402

from layout import load_scenario  # noqa: E402
from replay import Grid, load_trajectory, timeline  # noqa: E402
from scene import _box, _tag, add_topdown_camera, build_scene  # noqa: E402

BUMP_M = 0.35   # how far the robot noses toward a blocked edge on a rejected forward move
SUBSTEPS = 6    # eased samples per motion segment


def smooth(u):
    return u * u * (3 - 2 * u)


def look_at(stage, path, eye, target):
    cam = UsdGeom.Camera.Define(stage, path)
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
    xf = UsdGeom.Xformable(cam)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(m)
    cam.GetFocalLengthAttr().Set(18.0)
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.1, 1000.0))
    return cam


def write(method, seed):
    scenario = load_scenario(args.split, args.idx)
    traj = load_trajectory(args.split, args.idx, method, seed)
    memory = "current" not in method
    omni.usd.get_context().new_stage()
    app.update()
    stage = omni.usd.get_context().get_stage()
    L = build_scene(stage, scenario)
    g = Grid(L)
    s = L.s
    segs = timeline(scenario, traj["actions"], memory, args.sec_move, args.sec_turn, grid=g)
    assert [list(p_) for p_ in [segs[0][4]] + [x[4] for x in segs[1:]]] == traj["poses"], "replay != exported poses"

    # --- knowledge overlays: one gold/green/red strip per edge, visibility over time ---
    UsdGeom.Xform.Define(stage, "/World/Knowledge")
    overlay = {}
    for e in L.edges:
        mx, my = L.edge_mid(e)
        vert = L.edge_vertical(e)
        for kind, color, width, z in [("view", "view", 0.55, 0.020), ("open", "seen_open", 0.22, 0.026),
                                      ("blocked", "seen_blocked", 0.22, 0.026)]:
            size = (width, s, 0.004) if vert else (s, width, 0.004)
            prim = _box(stage, f"/World/Knowledge/edge_{e:02d}_{kind}", (mx, my, z), size, color)
            _tag(prim, f"knowledge_{kind}")
            prim.CreateAttribute("warehouse:edgeId", Sdf.ValueTypeNames.Int, custom=True).Set(e)
            overlay[(e, kind)] = UsdGeom.Imageable(prim)

    fps = args.fps
    last = {}
    for t0, t1, kind, before, after, view, status in segs:
        tc = t1 * fps
        for (e, k), img in overlay.items():
            vis = (e in view) if k == "view" else (status.get(e) == k)
            if last.get((e, k)) != vis:
                img.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if vis else UsdGeom.Tokens.invisible, Usd.TimeCode(tc))
                last[(e, k)] = vis

    # --- robot: eased translate + unwrapped yaw samples ---
    api = UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/Robot"))

    def put(t, x, y, yaw):
        tc = Usd.TimeCode(t * fps)
        api.SetTranslate(Gf.Vec3d(x, y, 0.0), tc)
        api.SetRotate(Gf.Vec3f(0.0, 0.0, yaw), UsdGeom.XformCommonAPI.RotationOrderXYZ, tc)

    yaw = float(L.yaw[scenario["heading"]])
    x, y = L.node_xy(scenario["start"])
    put(0.0, x, y, yaw)
    for t0, t1, kind, before, after, *_ in segs[1:]:
        for i in range(1, SUBSTEPS + 1):
            u = smooth(i / SUBSTEPS)
            t = t0 + (t1 - t0) * i / SUBSTEPS
            if kind == "move":
                (x0, y0), (x1, y1) = L.node_xy(before[0]), L.node_xy(after[0])
                put(t, x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, yaw)
            elif kind == "bump":
                d = BUMP_M * math.sin(math.pi * i / SUBSTEPS)
                h = math.radians(yaw)
                put(t, x + d * math.cos(h), y + d * math.sin(h), yaw)
            else:
                dyaw = 90.0 if kind == "left" else -90.0
                put(t, x, y, yaw + dyaw * u)
        if kind in ("left", "right"):
            yaw += 90.0 if kind == "left" else -90.0
        x, y = L.node_xy(after[0])
    end_t = segs[-1][1] + args.hold
    put(end_t, x, y, yaw)

    # --- cameras ---
    add_topdown_camera(stage, L.view())
    cx, cy = (L.m["aisles"] - 1) * s / 2, (L.m["levels"] - 1) * s / 2
    look_at(stage, "/World/OverviewCamera", (cx - 14, cy - 26, 22), (cx, cy, 0))
    look_at(stage, "/World/Robot/FollowCamera", (-5.0, 0.0, 3.5), (2.0, 0.0, 0.5))

    # --- timeline + metadata ---
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(math.ceil(end_t * fps))
    world = stage.GetPrimAtPath("/World")
    for k, v in [("method", method), ("seed", seed), ("success", traj["success"]), ("n_actions", traj["n_actions"]),
                 ("invalid_moves", traj["invalid_moves"]), ("memory", memory),
                 ("sec_per_move", args.sec_move), ("sec_per_turn", args.sec_turn)]:
        world.SetCustomDataByKey(f"warehouse:{k}", v)

    slug = re.sub(r"[^a-z]+", "_", method.lower()).strip("_")
    out = Path(args.out) / f"{args.split}{args.idx}_{slug}_s{seed}.usda"
    out.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(out))
    samples = verify(out, L, segs, yaw_unwrapped_end=yaw)
    (out.with_suffix(".samples.json")).write_text(json.dumps(dict(scenario=scenario, method=method, seed=seed,
                                                                  fps=fps, samples=samples)))
    info = dict(file=out.name, split=args.split, idx=args.idx, method=method, seed=seed, success=traj["success"],
                n_actions=traj["n_actions"], invalid_moves=traj["invalid_moves"], seconds=round(end_t, 2),
                frames=math.ceil(end_t * fps) + 1, fps=fps, size_mb=round(out.stat().st_size / 1e6, 2))
    print("[replay]", json.dumps(info))
    return info


def verify(path, L, segs, yaw_unwrapped_end):
    """Reopen the written file and check robot pose + overlay visibility at every action boundary."""
    st = Usd.Stage.Open(str(path))
    fps = st.GetTimeCodesPerSecond()
    api = UsdGeom.XformCommonAPI(st.GetPrimAtPath("/World/Robot"))
    bad = 0
    for t0, t1, kind, before, after, view, status in segs:
        tc = Usd.TimeCode(t1 * fps)
        tr, rot, *_ = api.GetXformVectors(tc)
        x, y = L.node_xy(after[0])
        want_yaw = L.yaw[after[1]]
        bad += abs(tr[0] - x) > 1e-4 or abs(tr[1] - y) > 1e-4 or abs((rot[2] - want_yaw + 180) % 360 - 180) > 1e-3
        for e in L.edges:
            for k in ("view", "open", "blocked"):
                vis = UsdGeom.Imageable(st.GetPrimAtPath(f"/World/Knowledge/edge_{e:02d}_{k}")).ComputeVisibility(tc)
                want = (e in view) if k == "view" else (status.get(e) == k)
                bad += (vis != UsdGeom.Tokens.invisible) != want
    assert bad == 0, f"{bad} mismatches in {path.name}"
    samples = []
    for f in range(int(st.GetStartTimeCode()), int(st.GetEndTimeCode()) + 1, 3):
        tr, rot, *_ = api.GetXformVectors(Usd.TimeCode(f))
        samples.append([f / fps, round(tr[0], 3), round(tr[1], 3), round(rot[2], 2)])
    print(f"[verify] {path.name}: pose + {len(L.edges) * 3} overlays match at all {len(segs)} action boundaries")
    return samples


infos = [write(m, -1 if m.startswith(("Replan", "Oracle")) else args.seed) for m in args.methods]
idx_path = Path(args.out) / "index.json"
old = json.loads(idx_path.read_text()) if idx_path.exists() else []
keep = [o for o in old if o["file"] not in {i["file"] for i in infos}]
idx_path.write_text(json.dumps(keep + infos, indent=1))
app.close()
