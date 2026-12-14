"""Render a replay USD to PNG frames (and an mp4 if ffmpeg is available). For a machine where RTX works.

Run:  /isaacsim/python.sh isaac/render_replay.py isaac/replays/test12_dqn_memory_s0.usda --camera follow
Cameras: topdown | overview | follow.  Frames go to <usd name>_<camera>/frame_00000.png.
NOTE: written on a machine without a working GPU renderer, so this script is untested.
      The GUI route always works: open the .usda, pick a camera in the viewport, press Play
      (or use Window > Movie Capture).
"""
import argparse
import shutil
import subprocess
from pathlib import Path

CAMERAS = {"topdown": "/World/TopDownCamera", "overview": "/World/OverviewCamera", "follow": "/World/Robot/FollowCamera"}

p = argparse.ArgumentParser()
p.add_argument("usd")
p.add_argument("--camera", default="overview", choices=list(CAMERAS))
p.add_argument("--width", type=int, default=1280)
p.add_argument("--height", type=int, default=720)
p.add_argument("--every", type=int, default=1, help="render every Nth frame")
p.add_argument("--subframes", type=int, default=4, help="RTX subframes per frame (quality)")
args = p.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402

usd = Path(args.usd).resolve()
omni.usd.get_context().open_stage(str(usd))
app.update()
stage = omni.usd.get_context().get_stage()
fps = stage.GetTimeCodesPerSecond()
start, end = int(stage.GetStartTimeCode()), int(stage.GetEndTimeCode())
w, h = args.width, args.height
if args.camera == "topdown":  # keep the top-down camera's map aspect
    cam = stage.GetPrimAtPath(CAMERAS["topdown"])
    ha, va = cam.GetAttribute("horizontalAperture").Get(), cam.GetAttribute("verticalAperture").Get()
    w = int(round(h * ha / va))

out = usd.with_name(f"{usd.stem}_{args.camera}")
out.mkdir(exist_ok=True)
rp = rep.create.render_product(CAMERAS[args.camera], (w, h))
rgb = rep.AnnotatorRegistry.get_annotator("rgb")
rgb.attach(rp)
timeline = omni.timeline.get_timeline_interface()
timeline.set_time_codes_per_second(fps)

frames = list(range(start, end + 1, args.every))
for i, f in enumerate(frames):
    timeline.set_current_time(f / fps)
    app.update()
    rep.orchestrator.step(rt_subframes=args.subframes, pause_timeline=True)
    Image.fromarray(rgb.get_data()[..., :3]).save(out / f"frame_{i:05d}.png")
    if i % 100 == 0:
        print(f"[render] {i + 1}/{len(frames)}")
print(f"[render] {len(frames)} frames -> {out}")

if shutil.which("ffmpeg"):
    mp4 = out.with_suffix(".mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps / args.every),
                    "-i", str(out / "frame_%05d.png"), "-pix_fmt", "yuv420p",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(mp4)], check=True)
    print(f"[render] video -> {mp4}")
app.close()
