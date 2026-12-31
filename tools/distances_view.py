#!/usr/bin/env python3
"""The film and the data for the animation about camera distances.

    python3 tools/distances_view.py /path/to/nuscenes data scene-0796 CAM_BACK out/      # needs Pillow and ffmpeg

Uses data/cues.csv (see judge_distances.py). nuScenes' license applies to both files (see extract_lead_car.py).
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from extract_cues import overlap
from extract_images import WANTED, Photos, rectangle
from extract_lead_car import Track, rotation
from extract_scene import RADARS
from extract_sightings import CAMERAS

FPS, SIZE = 12, (960, 432)  # the upper and lower edge of the photos are cut off
TOP = 108                   # photo pixels


def main(root, data, scene, channel, out):
    root = [Path(r) for r in root.split(",")]
    p = Photos(root[0], key_frames_only=False)
    begin = min(d["timestamp"] for d in p.data if p.scene(d) == scene and p.channel(d) in RADARS) / 1e6
    photos = sorted((d for d in p.photos if p.scene(d) == scene and p.channel(d) == channel), key=lambda d: d["timestamp"])
    cues = {}
    for r in csv.DictReader((data / "cues.csv").open()):
        if r["scene"] == scene and r["camera"] == str(CAMERAS.index(channel)) and r["age"] == "0":
            cues.setdefault(round(float(r["time_s"]), 2), []).append(r)
    objects = {}
    for boxes in p.boxes.values():
        for a in boxes:
            if p.scenes[p.samples[a["sample_token"]]["scene_token"]]["name"] == scene and p.kind(a).startswith(WANTED):
                objects.setdefault(a["instance_token"], []).append(a)
    tracks = [(Track(b, p.samples), b[0]) for b in objects.values() if len(b) > 1]
    names, frames = {}, []
    out.mkdir(parents=True, exist_ok=True)
    times = np.arange(photos[0]["timestamp"] / 1e6, photos[-1]["timestamp"] / 1e6, 1 / FPS)
    with tempfile.TemporaryDirectory() as folder:
        for i, now in enumerate(times):
            d = max((q for q in photos if q["timestamp"] / 1e6 <= now + 1e-3), key=lambda q: q["timestamp"])
            picture = Image.open(next(r / d["filename"] for r in root if (r / d["filename"]).exists()))
            picture.crop((0, TOP, 1600, TOP + 720)).resize(SIZE, Image.LANCZOS).save(f"{folder}/{i:04d}.png")
            t = d["timestamp"] / 1e6
            pose, mount = p.poses[d["ego_pose_token"]], p.mounts[d["calibrated_sensor_token"]]
            place = (np.array(pose["translation"]) + rotation(pose["rotation"]) @ np.array(mount["translation"]))[:2]
            seen = []
            for k, (track, a) in enumerate(tracks):
                if track.t[0] - 0.05 <= t <= track.t[-1] + 0.05:
                    center, ahead = track.at(t)
                    half = np.arctan2(ahead[1], ahead[0]) / 2
                    box = rectangle(dict(a, translation=center, rotation=[np.cos(half), 0, 0, np.sin(half)]), pose, mount)
                    if box:
                        seen.append((k, box, float(np.hypot(*(center[:2] - place)))))
            key = round(t - begin, 2)
            here = next((cues[k] for k in (key, round(key + 0.01, 2), round(key - 0.01, 2)) if k in cues), [])
            cars, angle = [], None
            for r in here:
                box = [float(r[n]) for n in ("left", "top", "right", "bottom")]
                angle = float(r["angle"])
                k, rectangle_, true = max(seen, key=lambda s: overlap(s[1], box), default=(None, None, 0))
                if k is None or overlap(rectangle_, box) < 0.4 or r["cut"] == "1" or box[3] > 895:
                    k, true = None, 0
                f = SIZE[0] / 1600
                cars.append([names.setdefault(k, len(names)) if k is not None else -1, round(box[0] * f), round((box[1] - TOP) * f), round(box[2] * f),
                             round((box[3] - TOP) * f), round(true, 1), *(round(float(r[n]), 1) for n in ("flat", "tilt", "height", "both"))])
            frames.append({"tilt": round(float(np.degrees(angle)), 2) if angle is not None else frames[-1]["tilt"] if frames else 0, "cars": cars})
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{folder}/%04d.png", "-c:v", "libx264", "-preset", "veryslow",
                        "-crf", "29", "-g", str(FPS), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / "distances.mp4")], check=True)
    (out / "distances.json").write_text(json.dumps({"credit": f"Film and data: nuScenes ({scene}), \u00a9 Motional, CC BY-NC-SA 4.0", "fps": FPS, "size": SIZE,
                                                    "frames": frames}, separators=(",", ":"), ensure_ascii=False))
    all_cars = np.array([c[5:] for f in frames for c in f["cars"] if c[0] >= 0 and 8 < c[5] < 60])
    print(len(frames), "frames,", len(names), "cars, median errors", *(f"{np.median(np.abs(np.where(all_cars[:, k] > 0, all_cars[:, k], 150) / all_cars[:, 0] - 1)):.2f}" for k in range(1, 5)),
          *(f"{f.name} {f.stat().st_size / 1e3:.0f} kB" for f in sorted(out.iterdir())), "tilt", [f["tilt"] for f in frames[::20]])


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    main(sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5]))
