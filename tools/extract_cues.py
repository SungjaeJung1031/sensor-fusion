#!/usr/bin/env python3
"""Like extract_sightings.py, with everything that helps to find out how far away a car is.

    python3 tools/extract_cues.py /path/to/nuscenes data/scenes data/flow.csv

Reads the boxes that flow_boxes.py followed and writes NAME_cues.csv for each scene. nuScenes' license
also applies to the CSV files this script writes (see extract_lead_car.py).
"""
import csv
import sys
from pathlib import Path

import numpy as np

from extract_images import HEIGHT, WANTED, WIDTH, Photos, rectangle
from extract_lead_car import Track, rotation
from extract_scene import RADARS
from extract_sightings import CAMERAS

COLUMNS = ["time_s", "camera", "camera_x", "camera_y", "camera_vx", "camera_vy", "camera_height", "score", "kind", "direction", "half_width",
           "down", "tall", "cut", "growth", "points", "age", "true_road", "left", "top", "right", "bottom"]


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h) if w > 0 and h > 0 else 0.0


def main(root, out, flow):
    found = {}
    for r in csv.DictReader(open(flow)):
        found.setdefault(r["file"], []).append(r)
    p = Photos(root, key_frames_only=False)
    by_object = {}
    for boxes in p.boxes.values():
        for a in boxes:
            by_object.setdefault(a["instance_token"], []).append(a)

    for scene in sorted({p.scene(d) for d in p.data}):
        radar = sorted((d for d in p.data if p.scene(d) == scene and p.channel(d) in RADARS), key=lambda d: d["timestamp"])
        when = np.array([d["timestamp"] for d in radar]) / 1e6
        where = np.array([p.poses[d["ego_pose_token"]]["translation"][:2] for d in radar])
        own_at = lambda t: np.array([np.interp(t, when, where[:, k]) for k in range(2)])
        objects = []  # the annotated vehicles, for the test with the true height of the road
        for boxes in by_object.values():
            if p.scenes[p.samples[boxes[0]["sample_token"]]["scene_token"]]["name"] == scene and p.kind(boxes[0]).startswith(WANTED) and len(boxes) > 1:
                objects.append((Track(boxes, p.samples), boxes))
        rows = []
        for d in p.photos:
            if p.scene(d) != scene:
                continue
            t = d["timestamp"] / 1e6
            pose, mount = p.poses[d["ego_pose_token"]], p.mounts[d["calibrated_sensor_token"]]
            to_ground, k = rotation(pose["rotation"]) @ rotation(mount["rotation"]), np.array(mount["camera_intrinsic"])
            place = np.array(pose["translation"]) + rotation(pose["rotation"]) @ np.array(mount["translation"])
            velocity = (own_at(t + 0.1) - own_at(t - 0.1)) / (min(t + 0.1, when[-1]) - max(t - 0.1, when[0]))
            ray = lambda u, v: to_ground @ np.array([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], 1.0])
            angle = lambda r: np.arctan2(r[1], r[0])
            photo = [t - when[0], CAMERAS.index(p.channel(d)), *(place[:2] - where[0]), *velocity, place[2] - pose["translation"][2]]
            boxes = found.get(d["filename"], [])
            truth = []
            if boxes:
                for track, annotations in objects:
                    if track.t[0] - 0.05 <= t <= track.t[-1] + 0.05:
                        center, ahead = track.at(t)
                        half = np.arctan2(ahead[1], ahead[0]) / 2
                        a = dict(annotations[0], translation=center, rotation=[np.cos(half), 0, 0, np.sin(half)])
                        r = rectangle(a, pose, mount)
                        if r:
                            truth.append((r, center[2] - a["size"][2] / 2 - pose["translation"][2]))
            for b in boxes:
                left, top, right, bottom = (float(b[n]) for n in ("left", "top", "right", "bottom"))
                low = ray((left + right) / 2, bottom)
                width = np.remainder(angle(ray(left, (top + bottom) / 2)) - angle(ray(right, (top + bottom) / 2)), 2 * np.pi) / 2
                best = max(((overlap(r, (left, top, right, bottom)), road) for r, road in truth), default=(0, 0))
                growth = float(b["growth"])
                rows.append([*photo, float(b["score"]), int(b["kind"]), angle(ray((left + right) / 2, (top + bottom) / 2)), width,
                             np.arctan2(-low[2], np.hypot(low[0], low[1])), (bottom - top) / k[1, 1],
                             int(left < 5 or right > WIDTH - 5) + 2 * int(top < 5 or bottom > HEIGHT - 5),
                             growth if np.isfinite(growth) else 0.0, int(b["points"]), int(b["age"]), best[1] if best[0] > 0.3 else 9.0, left, top, right, bottom])
            if not boxes:
                rows.append([*photo, *[0] * 15])
        rows.sort(key=lambda r: (r[0], r[1]))
        with (out / f"{scene}_cues.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(COLUMNS)
            w.writerows([str(v) if isinstance(v, int) else f"{v:.5f}" for v in r] for r in rows)
        print(f"{scene}: {sum(r[7] > 0 for r in rows)} boxes, {sum(r[16] > 0 for r in rows)} of them carried on by the flow")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
