#!/usr/bin/env python3
"""How good are the distances that better_distance finds without a radar?

    build/better_distance data/scenes scene-0061 [all scenes] --cues data/cues.csv
    python3 tools/judge_distances.py /path/to/nuscenes data

Compares them with the annotated cars in the key frames, always for the same cars: found by the network, at least
60% visible, completely in the photo, 8 to 60 m away. The last lines test the growth in the photos: the distance is the
closing speed divided by the growth, here with the true closing speed.
"""
import csv
import sys
from pathlib import Path

import numpy as np

from extract_cues import overlap
from extract_images import WANTED, Photos, rectangle
from extract_scene import RADARS
from extract_sightings import CAMERAS

METHODS = {"flat": "flat road", "tilt": "tilted road", "height": "height of the car", "both": "tilt and height", "truth": "true height of the road"}
TUNING = ("scene-0061", "scene-0103", "scene-0553", "scene-0655", "scene-0757")


def report(name, estimate, truth):
    error = np.abs(np.where(estimate > 0, estimate, 150) / truth - 1)
    print(f"  {name:26s} median error {np.median(error):6.1%}   within 10%: {np.mean(error < 0.1):4.0%}   within 20%: {np.mean(error < 0.2):4.0%}")


def main(root, data):
    p = Photos(root, key_frames_only=False)
    cues, growths, before = {}, {}, {}
    for r in csv.DictReader((data / "cues.csv").open()):
        cues.setdefault((r["scene"], int(r["camera"]), round(float(r["time_s"]), 2)), []).append(r)
    objects = {}
    for boxes in p.boxes.values():
        for a in boxes:
            objects.setdefault(a["instance_token"], []).append(a)
    for boxes in objects.values():
        boxes.sort(key=lambda a: p.samples[a["sample_token"]]["timestamp"])
    first, own = {}, {}
    for d in p.data:
        if p.channel(d) in RADARS:
            s = p.scene(d)
            first[s] = min(first.get(s, np.inf), d["timestamp"])
            own.setdefault(s, []).append((d["timestamp"] / 1e6, *p.poses[d["ego_pose_token"]]["translation"][:2]))
    own = {s: np.array(sorted(v)) for s, v in own.items()}

    # The mean growth over the last half second: the box in the photo before is the one that overlaps most.
    for s in first:
        last = {}
        for r in csv.DictReader((data / f"scenes/{s}_cues.csv").open()):
            t, c, box = float(r["time_s"]), int(r["camera"]), [float(r[k]) for k in ("left", "top", "right", "bottom")]
            if float(r["score"]) == 0:
                continue
            now, old = last.setdefault(c, [None, [], []]), None
            if now[0] != t:
                now[0], now[1], now[2] = t, now[2], []
            old = max(now[1], key=lambda o: overlap(o[0], box), default=None)
            history = (old[1] if old and overlap(old[0], box) > 0.4 else []) + ([float(r["growth"])] if int(r["points"]) >= 8 else [])
            now[2].append((box, history[-6:]))
            growths[(s, c, round(t, 2), round(box[0], 1), round(box[1], 1))] = history[-6:]

    rows = []
    for d in p.photos:
        if not d["is_key_frame"]:
            continue
        s, c = p.scene(d), CAMERAS.index(p.channel(d))
        t = (d["timestamp"] - first[s]) / 1e6
        here = next((cues[k] for k in ((s, c, round(t + e, 2)) for e in (0, 0.01, -0.01)) if k in cues), [])
        here = [(r, [float(r[k]) for k in ("left", "top", "right", "bottom")]) for r in here if r["age"] == "0"]
        pose, mount = p.poses[d["ego_pose_token"]], p.mounts[d["calibrated_sensor_token"]]
        for a in p.boxes.get(d["sample_token"], []):
            if not p.kind(a).startswith(WANTED) or int(a["visibility_token"]) < 3:
                continue
            box = rectangle(a, pose, mount)
            best = max(here, key=lambda h: overlap(h[1], box), default=None) if box else None
            if best is None or overlap(best[1], box) < 0.5 or best[0]["cut"] == "1" or best[1][3] > 895 or best[1][1] < 5:
                continue
            r = best[0]
            to_car = np.array(a["translation"][:2]) - own[s][0, 1:] - (float(r["camera_x"]), float(r["camera_y"]))
            distance = np.hypot(*to_car)
            if not 8 < distance < 60:
                continue
            boxes = objects[a["instance_token"]]
            i = next(k for k, b in enumerate(boxes) if b["token"] == a["token"])
            u, v = boxes[max(i - 1, 0)], boxes[min(i + 1, len(boxes) - 1)]
            dt = (p.samples[v["sample_token"]]["timestamp"] - p.samples[u["sample_token"]]["timestamp"]) / 1e6
            speed = (np.array(v["translation"][:2]) - u["translation"][:2]) / dt if dt else np.zeros(2)
            now = d["timestamp"] / 1e6
            drive = [(np.interp(now + 0.1, own[s][:, 0], own[s][:, k]) - np.interp(now - 0.1, own[s][:, 0], own[s][:, k])) / 0.2 for k in (1, 2)]
            closing = -float((speed - drive) @ to_car) / distance
            g = growths.get((s, c, round(float(r["time_s"]), 2), round(best[1][0], 1), round(best[1][1], 1)), [])
            rows.append((s not in TUNING, distance, r["radar"] == "1", *(float(r[m]) for m in METHODS), closing, np.mean(g) if len(g) >= 4 else np.nan))
    rows = np.array(rows, float)
    for new, name in ((0, "tuning scenes"), (1, "new scenes")):
        q = rows[rows[:, 0] == new]
        print(f"{name}: {len(q)} cars")
        for k, label in enumerate(METHODS.values()):
            report(label, q[:, 3 + k], q[:, 1])
        alone = q[q[:, 2] == 0]
        print(f" of these, {len(alone)} cars that no radar was tracking, so that they didn't teach the tilt themselves")
        for k, label in enumerate(METHODS.values()):
            report(label, alone[:, 3 + k], alone[:, 1])
        print(" growth")
        for low in (4, 8):
            m = (np.abs(q[:, -2]) > low) & np.isfinite(q[:, -1])
            with np.errstate(divide="ignore"):
                z = q[m, -2] / q[m, -1]
            if m.sum() > 30:
                report(f"growth, over {low} m/s ({m.sum()})", z, q[m, 1])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
