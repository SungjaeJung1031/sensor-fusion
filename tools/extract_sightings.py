#!/usr/bin/env python3
"""Turn the boxes that find_cars found into directions on the ground, for the scenes of extract_scene.py.

    python3 tools/extract_sightings.py /path/to/nuscenes data/scenes images.csv found.csv [more pairs]

Writes NAME_sightings.csv for each scene, sorted by time. For each box: the direction from the camera to
the middle of the box, half the width of the box as an angle, and the distance at which the ray through
its lower edge meets the ground. The last one is rough: it assumes a flat road.

nuScenes' license also applies to the CSV files this script writes (see extract_lead_car.py).
"""
import csv
import sys
from pathlib import Path

import numpy as np

from extract_images import HEIGHT, WIDTH, Photos
from extract_lead_car import rotation, yaw_of
from extract_scene import RADARS

CAMERAS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_BACK"]
MIN_SCORE = 0.1   # the tracker chooses its own limit above that
FARTHEST = 150.0  # m, for rays that hardly reach the ground
COLUMNS = ["time_s", "camera", "own_x", "own_y", "own_yaw", "camera_x", "camera_y", "score", "direction", "half_width",
           "distance", "cut", "left", "top", "right", "bottom"]


def main(root, out, pairs):
    found = {}  # by file name
    for images, boxes in pairs:
        files = {r["image"]: r["file"] for r in csv.DictReader(open(images))}
        for name in files.values():
            found.setdefault(name, [])
        for r in csv.DictReader(open(boxes)):
            if float(r["score"]) >= MIN_SCORE:
                found[files[r["image"]]].append([float(r[k]) for k in ("left", "top", "right", "bottom", "score")])

    p = Photos(root, key_frames_only=False)
    for scene in sorted({p.scene(d) for d in p.data}):
        radar = [d for d in p.data if p.scene(d) == scene and p.channel(d) in RADARS]
        first = min(radar, key=lambda d: d["timestamp"])
        start = np.array(p.poses[first["ego_pose_token"]]["translation"][:2])
        rows, photos = [], 0
        for d in p.photos:
            if p.scene(d) != scene or d["filename"] not in found:
                continue
            photos += 1
            pose, mount = p.poses[d["ego_pose_token"]], p.mounts[d["calibrated_sensor_token"]]
            to_ground, k = rotation(pose["rotation"]) @ rotation(mount["rotation"]), np.array(mount["camera_intrinsic"])
            place = np.array(pose["translation"]) + rotation(pose["rotation"]) @ np.array(mount["translation"])
            ray = lambda u, v: to_ground @ np.array([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], 1.0])
            angle = lambda r: np.arctan2(r[1], r[0])
            photo = [(d["timestamp"] - first["timestamp"]) / 1e6, CAMERAS.index(p.channel(d)), *(np.array(pose["translation"][:2]) - start),
                     yaw_of(pose["rotation"]), *(place[:2] - start)]
            for left, top, right, bottom, score in found[d["filename"]]:
                low = ray((left + right) / 2, bottom)
                down = (place[2] - pose["translation"][2]) / -low[2] if low[2] < -1e-3 else np.inf
                width = angle(ray(left, (top + bottom) / 2)) - angle(ray(right, (top + bottom) / 2))
                rows.append([*photo, score, angle(ray((left + right) / 2, (top + bottom) / 2)), np.remainder(width, 2 * np.pi) / 2,
                             min(down * np.hypot(low[0], low[1]), FARTHEST), int(left < 5) + 2 * int(right > WIDTH - 5) + 4 * int(bottom > HEIGHT - 5),
                             left, top, right, bottom])
            if not found[d["filename"]]:
                rows.append([*photo, *[0] * 9])  # keeps the photo
        rows.sort(key=lambda r: (r[0], r[1]))
        with (out / f"{scene}_sightings.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(COLUMNS)
            for r in rows:
                w.writerow([str(v) if isinstance(v, int) else f"{v:.4f}" for v in r])
        print(f"{scene}: {photos} photos, {sum(r[7] > 0 for r in rows)} boxes")


if __name__ == "__main__":
    if len(sys.argv) < 5 or len(sys.argv) % 2 == 0:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), list(zip(sys.argv[3::2], sys.argv[4::2])))
