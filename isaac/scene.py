"""Build the warehouse scene on a USD stage (needs Isaac Sim's Python for pxr).

Every prim made here has a `warehouse:kind` attribute and a semantic class label.
Obstacles also carry `warehouse:edgeId` and `warehouse:edgeName`.
"""

from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

from layout import GOAL_RADIUS, OBSTACLE_SIZE, RACK_HEIGHT, RACK_LEVELS, Layout

COLORS = {
    "floor": (0.55, 0.55, 0.53),
    "lane": (0.85, 0.85, 0.80),
    "rack_post": (0.10, 0.25, 0.60),
    "rack_shelf": (0.85, 0.55, 0.15),
    "obstacle": (0.80, 0.08, 0.08),
    "goal": (1.00, 0.80, 0.00),
    "start": (0.15, 0.45, 0.90),
    "robot": (0.10, 0.10, 0.12),
    "robot_nose": (0.20, 0.80, 0.95),
    "view": (1.00, 0.85, 0.20),          # notebook: gold = current view
    "seen_open": (0.17, 0.63, 0.17),     # green = seen open
    "seen_blocked": (0.84, 0.15, 0.16),  # red = seen blocked
}

try:
    from isaacsim.core.experimental.utils.semantics import add_labels
except ImportError:  # older layout of the same helper
    from isaacsim.core.utils.semantics import add_labels

def _material(stage, name):
    path = f"/World/Looks/{name}"
    mat = UsdShade.Material.Get(stage, path)
    if mat:
        return mat
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*COLORS[name]))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat

def _tag(prim, kind, label=None):
    prim.CreateAttribute("warehouse:kind", Sdf.ValueTypeNames.String, custom=True).Set(kind)
    add_labels(prim, labels=[label or kind], taxonomy="class")

def _box(stage, path, center, size, color):
    """Axis-aligned box: center (x, y, z), size (sx, sy, sz)."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.GetSizeAttr().Set(1.0)
    api = UsdGeom.XformCommonAPI(cube)
    api.SetTranslate(Gf.Vec3d(*center))
    api.SetScale(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(_material(stage, color))
    return cube.GetPrim()

def _cylinder(stage, path, center, radius, height, color, axis="Z"):
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.GetRadiusAttr().Set(radius)
    cyl.GetHeightAttr().Set(height)
    cyl.GetAxisAttr().Set(axis)
    UsdGeom.XformCommonAPI(cyl).SetTranslate(Gf.Vec3d(*center))
    UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(_material(stage, color))
    return cyl.GetPrim()

def build_scene(stage, scenario, layout=None):
    """Floor, lanes, racks, obstacles, goal, start pad and robot for one scenario."""
    L = layout or Layout()
    s = L.s
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    for k, v in [("scenario_id", scenario["id"]), ("start", scenario["start_name"]),
                 ("goal", scenario["goal_name"]), ("heading", scenario["heading_name"])]:
        world.SetCustomDataByKey(f"warehouse:{k}", v)
    world.SetCustomDataByKey("warehouse:waypoint_spacing_m", s)

    # Lights
    UsdLux.DomeLight.Define(stage, "/World/Lights/Dome").GetIntensityAttr().Set(800)
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.GetIntensityAttr().Set(2500)
    UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(20, 10, 0))

    # Floor (1 spacing of margin around the grid) and floor tape along every edge
    nx, ny = L.m["aisles"], L.m["levels"]
    _tag(_box(stage, "/World/Floor", ((nx - 1) * s / 2, (ny - 1) * s / 2, -0.05),
              ((nx + 1) * s, (ny + 1) * s, 0.1), "floor"), "floor")
    UsdGeom.Xform.Define(stage, "/World/Lanes")
    for e in L.edges:
        mx, my = L.edge_mid(e)
        size = (0.12, s + 0.12, 0.01) if L.edge_vertical(e) else (s + 0.12, 0.12, 0.01)
        p = _box(stage, f"/World/Lanes/edge_{e:02d}", (mx, my, 0.005), size, "lane")
        _tag(p, "lane")
        p.CreateAttribute("warehouse:edgeId", Sdf.ValueTypeNames.Int, custom=True).Set(e)

    # Racks: 4 posts + shelf boards per block
    UsdGeom.Xform.Define(stage, "/World/Racks")
    for name, (cx, cy), (sx, sy) in L.racks():
        rack = UsdGeom.Xform.Define(stage, f"/World/Racks/{name}").GetPrim()
        _tag(rack, "rack")
        for i, (dx, dy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
            _box(stage, f"{rack.GetPath()}/post_{i}", (cx + dx * (sx / 2 - 0.05), cy + dy * (sy / 2 - 0.05), RACK_HEIGHT / 2),
                 (0.1, 0.1, RACK_HEIGHT), "rack_post")
        for i, z in enumerate(RACK_LEVELS):
            _box(stage, f"{rack.GetPath()}/shelf_{i}", (cx, cy, z), (sx, sy, 0.05), "rack_shelf")

    # Obstacles: one per blocked edge, centered on the edge
    UsdGeom.Xform.Define(stage, "/World/Obstacles")
    for e in scenario["blocked_edges"]:
        mx, my = L.edge_mid(e)
        ox, oy, oz = OBSTACLE_SIZE
        p = _box(stage, f"/World/Obstacles/obstacle_edge_{e:02d}", (mx, my, oz / 2), (ox, oy, oz), "obstacle")
        _tag(p, "obstacle")
        p.CreateAttribute("warehouse:edgeId", Sdf.ValueTypeNames.Int, custom=True).Set(e)
        p.CreateAttribute("warehouse:edgeName", Sdf.ValueTypeNames.String, custom=True).Set("-".join(L.edges[e]["names"]))

    # Goal marker (disk + pole) and start pad
    gx, gy = L.node_xy(scenario["goal"])
    goal = UsdGeom.Xform.Define(stage, "/World/Goal").GetPrim()
    _tag(goal, "goal")
    goal.CreateAttribute("warehouse:node", Sdf.ValueTypeNames.String, custom=True).Set(scenario["goal_name"])
    _cylinder(stage, "/World/Goal/disk", (gx, gy, 0.015), GOAL_RADIUS, 0.02, "goal")
    _cylinder(stage, "/World/Goal/pole", (gx, gy, 1.25), 0.05, 2.5, "goal")
    sx, sy = L.node_xy(scenario["start"])
    _tag(_box(stage, "/World/StartPad", (sx, sy, 0.012), (1.0, 1.0, 0.012), "start"), "start")

    # Robot placeholder: body + nose pointing along local +x. Pose is set directly (kinematic).
    robot = UsdGeom.Xform.Define(stage, "/World/Robot")
    _tag(robot.GetPrim(), "robot")
    _box(stage, "/World/Robot/body", (0, 0, 0.25), (0.8, 0.6, 0.4), "robot")
    _box(stage, "/World/Robot/nose", (0.38, 0, 0.47), (0.25, 0.3, 0.05), "robot_nose")
    set_robot_pose(stage, sx, sy, L.yaw[scenario["heading"]])
    return L

def set_robot_pose(stage, x, y, yaw_deg):
    api = UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/Robot"))
    api.SetTranslate(Gf.Vec3d(x, y, 0.0))
    api.SetRotate(Gf.Vec3f(0.0, 0.0, yaw_deg))

def add_topdown_camera(stage, view, height=500.0, path="/World/TopDownCamera"):
    """Near-orthographic top-down camera (high and narrow) framing the notebook's map window."""
    cam = UsdGeom.Camera.Define(stage, path)
    w_m, h_m = view["x1"] - view["x0"], view["y1"] - view["y0"]
    aperture = 20.955
    cam.GetHorizontalApertureAttr().Set(aperture)
    cam.GetVerticalApertureAttr().Set(aperture * h_m / w_m)
    cam.GetFocalLengthAttr().Set(aperture * height / w_m)
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(1.0, height * 2))
    # Default camera looks down -z with +y up in the image, which is what we want.
    UsdGeom.XformCommonAPI(cam).SetTranslate(Gf.Vec3d((view["x0"] + view["x1"]) / 2, (view["y0"] + view["y1"]) / 2, height))
    return path


def scene_manifest(stage):
    """Read back every tagged prim: kind, semantic labels, world bounds, and extra tags."""
    cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
    rows = []
    for prim in stage.Traverse():
        kind = prim.GetAttribute("warehouse:kind")
        if not kind or not kind.HasValue():
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        row = dict(path=str(prim.GetPath()), kind=kind.Get(),
                   labels=sorted({str(v) for a in prim.GetAttributes() if a.GetName().startswith("semantics:labels:")
                                  for v in (a.Get() or [])}),
                   min=list(box.GetMin()), max=list(box.GetMax()))
        for name in ("warehouse:edgeId", "warehouse:edgeName", "warehouse:node"):
            a = prim.GetAttribute(name)
            if a and a.HasValue():
                row[name.split(":")[1]] = a.Get()
        if kind.Get() == "robot":
            api = UsdGeom.XformCommonAPI(prim)
            t, r, *_ = api.GetXformVectors(0)
            row["pose"] = dict(x=t[0], y=t[1], yaw_deg=r[2])
        rows.append(row)
    return rows
