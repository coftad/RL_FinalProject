"""Build the warehouse scene for one scenario, save it as USD, and render a top-down screenshot.

Run:  /isaacsim/python.sh isaac/build_scene.py --split test --idx 0
Out:  isaac/out/<split><idx>/scene.usda, scene_manifest.json, topdown_rgb.png, topdown_seg.npz, topdown_meta.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

p = argparse.ArgumentParser()
p.add_argument("--split", default="test", choices=["test", "val"])
p.add_argument("--idx", type=int, default=0)
p.add_argument("--px-per-m", type=int, default=40)
p.add_argument("--out", default=str(Path(__file__).resolve().parent / "out"))
p.add_argument("--no-render", action="store_true")
args = p.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402

from layout import Layout, load_scenario  # noqa: E402
from scene import add_topdown_camera, build_scene, scene_manifest  # noqa: E402

out = Path(args.out) / f"{args.split}{args.idx}"
out.mkdir(parents=True, exist_ok=True)

omni.usd.get_context().new_stage()
app.update()
stage = omni.usd.get_context().get_stage()
scenario = load_scenario(args.split, args.idx)
L = build_scene(stage, scenario)
view = L.view(args.px_per_m)
cam = add_topdown_camera(stage, view)
stage.GetRootLayer().Export(str(out / "scene.usda"))
(out / "scene_manifest.json").write_text(json.dumps(dict(
    split=args.split, idx=args.idx, scenario=scenario, view=view, prims=scene_manifest(stage)), indent=1))
print(f"[scene] {args.split} #{args.idx}: start {scenario['start_name']} {scenario['heading_name']}, "
      f"goal {scenario['goal_name']}, blocked {scenario['blocked_edges']} -> {out / 'scene.usda'}")

if not args.no_render:
    rp = rep.create.render_product(cam, (view["width"], view["height"]))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    seg = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
    rgb.attach(rp)
    seg.attach(rp)
    for _ in range(4):
        rep.orchestrator.step(rt_subframes=8)
    img = rgb.get_data()[..., :3]
    s = seg.get_data()
    labels = {int(k): v.get("class", "") for k, v in s["info"]["idToLabels"].items()}
    Image.fromarray(img).save(out / "topdown_rgb.png")
    np.savez_compressed(out / "topdown_seg.npz", ids=s["data"])
    (out / "topdown_meta.json").write_text(json.dumps(dict(
        split=args.split, idx=args.idx, scenario=scenario, view=view, labels=labels), indent=1))
    print(f"[scene] rendered {img.shape[1]}x{img.shape[0]}, labels {sorted(set(labels.values()))}")

app.close()
