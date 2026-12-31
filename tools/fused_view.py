#!/usr/bin/env python3
"""Turn the traces of fuse_camera and many_cars into the film and the data for the animation in the post.

    build/many_cars data/scenes scene-1077 --trace data/many_trace.csv
    build/fuse_camera data/scenes scene-1077 --trace data/fused_trace.csv
    python3 tools/fused_view.py /path/to/nuscenes data scene-1077 out/      # needs Pillow and ffmpeg

The film shows three cameras next to each other, 12 pictures per second. The data has one frame for each
picture. nuScenes' license applies to both (see extract_lead_car.py).
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from extract_images import Photos
from extract_scene import RADARS
from extract_sightings import CAMERAS
from why_missed import MIN_SPEED, NEAR, read, scan_starts

FPS = 12
SHOWN = {"CAM_FRONT": (0, 0, 750, 422), "CAM_FRONT_RIGHT": (752, 0, 374, 210), "CAM_BACK_RIGHT": (752, 212, 374, 210)}
SIZE = (1126, 422)
VIEW_X, VIEW_Y = 62, 21  # m ahead and behind, to each side


def film(photos, times, begin, root, out):
    pictures = {c: [(d["timestamp"] / 1e6 - begin, d["filename"]) for d in photos if d["channel"] == c] for c in SHOWN}
    with tempfile.TemporaryDirectory() as folder:
        for i, t in enumerate(times):
            sheet = Image.new("RGB", SIZE, "white")
            for c, (x, y, w, h) in SHOWN.items():
                name = max((p for p in pictures[c] if p[0] <= t + 1e-6), default=pictures[c][0])[1]
                sheet.paste(Image.open(next(r / name for r in root if (r / name).exists())).resize((w, h), Image.LANCZOS), (x, y))
            sheet.save(f"{folder}/{i:04d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{folder}/%04d.png", "-c:v", "libx264", "-preset",
                        "veryslow", "-crf", "29", "-g", str(FPS), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)


def main(root, data, scene, out):
    root = [Path(r) for r in root.split(",")]
    p = Photos(root[0], key_frames_only=False)
    mine = [dict(d, channel=p.channel(d)) for d in p.data if p.scene(d) == scene]
    begin = min(d["timestamp"] for d in mine if d["channel"] in RADARS) / 1e6
    r, objects = read(data / f"scenes/{scene}_returns.csv"), read(data / f"scenes/{scene}_objects.csv")
    tracks = {"fused": read(data / "fused_trace.csv"), "radar": read(data / "many_trace.csv")}
    boxes, sightings = read(data / "fused_trace.csv.photos"), read(data / f"scenes/{scene}_sightings.csv")
    starts = scan_starts(r)
    scan_t = r["time_s"][starts]
    times = np.arange(0, scan_t[-1], 1 / FPS)
    out.mkdir(parents=True, exist_ok=True)
    film([d for d in mine if d["channel"] in SHOWN], times, begin, root, out / "drive.mp4")

    own_at = lambda t: [np.interp(t, scan_t, v) for v in (r["own_x"][starts], r["own_y"][starts], np.unwrap(r["own_yaw"][starts]))]
    frames, half = [], lambda v: [round(round(float(k) * 2) / 2, 1) for q in v for k in q]
    for t in times:
        ox, oy, yaw = own_at(t)
        c, s = np.cos(yaw), np.sin(yaw)
        see = lambda x, y: ((x - ox) * c + (y - oy) * s, (y - oy) * c - (x - ox) * s)
        q = r[(r["time_s"] <= t) & (r["time_s"] > t - 0.077) & (r["range_m"] > 0)]
        d = q["radar_yaw"] + q["angle_rad"]
        x, y = see(q["radar_x"] + q["range_m"] * np.cos(d), q["radar_y"] + q["range_m"] * np.sin(d))
        speed = np.abs(q["rate_mps"] + q["radar_vx"] * np.cos(d) + q["radar_vy"] * np.sin(d))
        inside = (np.abs(x) < VIEW_X) & (np.abs(y) < VIEW_Y)
        clear = (q["moving"] == 1) & (q["clear"] == 1) & (speed > 1)
        vague = (q["moving"] == 1) & (q["clear"] == 0)
        points = [half(np.c_[x, y][inside & k]) for k in (~clear & ~vague, clear, vague)]

        scan = max(np.searchsorted(scan_t, t, side="right") - 1, 0)
        frame = {"own": [round(ox, 2), round(oy, 2), round(float(yaw), 4)], "still": points[0], "clear": points[1], "vague": points[2]}
        cars = []
        for k in np.unique(objects["object"]):
            o = objects[objects["object"] == k]
            if o["vehicle"][0] and o["time_s"][0] <= t <= o["time_s"][-1]:
                at = {n: float(np.interp(t, o["time_s"], o[n])) for n in ("x", "y", "yaw", "vx", "vy")}
                if np.hypot(at["vx"], at["vy"]) > MIN_SPEED and np.hypot(at["x"] - ox, at["y"] - oy) < NEAR:
                    cars.append((at, o["length"][0], o["width"][0]))
        for name, trace in tracks.items():
            now = trace[trace["scan"] == scan]
            u, v = see(now["x"], now["y"])
            now = now[(np.abs(u) < VIEW_X) & (np.abs(v) < VIEW_Y) & (np.hypot(u, v) < NEAR)]
            frame[name] = [[int(k["track"]), *(round(float(k[n]), 1) for n in ("x", "y", "vx", "vy"))] for k in now]
        frame["cars"] = [[*(round(float(k), 1) for k in see(at["x"], at["y"])), round(at["yaw"] - float(yaw), 2), round(float(l), 1), round(float(w), 1)]
                         for at, l, w in cars]

        frame["boxes"], frame["rays"] = [], []
        told = {k[0] for k in frame["fused"]}
        for i, channel in enumerate(CAMERAS):
            here = sightings[(sightings["camera"] == i) & (sightings["time_s"] <= t + 1e-6)]
            if len(here) == 0:
                continue
            here = here[here["time_s"] == here["time_s"].max()]
            for b in boxes[(boxes["camera"] == i) & (np.abs(boxes["time_s"] - here["time_s"][0]) < 2e-3)]:
                track = int(b["track"]) if int(b["track"]) in told else 0
                if channel in SHOWN:
                    x0, y0, w, _ = SHOWN[channel]
                    f = w / 1600
                    frame["boxes"].append([*(int(round(v)) for v in (x0 + b["left"] * f, y0 + b["top"] * f, x0 + b["right"] * f, y0 + b["bottom"] * f)), track])
                if track:
                    m = here[(np.abs(here["left"] - b["left"]) < 0.1) & (np.abs(here["top"] - b["top"]) < 0.1)][0]
                    frame["rays"].append([track, *(round(float(k), 1) for k in see(m["camera_x"], m["camera_y"])), round(float(m["direction"] - yaw), 3)])
        frames.append(frame)
    (out / "fused.json").write_text(json.dumps({"credit": "Film and data: nuScenes (scene-1077), \u00a9 Motional, CC BY-NC-SA 4.0", "fps": FPS, "size": SIZE,
                                                "frames": frames}, separators=(",", ":"), ensure_ascii=False))
    print(f"{len(frames)} frames", *(f"{f.name} {f.stat().st_size / 1e3:.0f} kB" for f in sorted(out.iterdir())))


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
