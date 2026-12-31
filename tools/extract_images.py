#!/usr/bin/env python3
"""List the annotated photos of nuScenes mini, and where the annotated vehicles are in them.

    python3 tools/extract_images.py /path/to/nuscenes data/

Writes images.csv (one line per photo) and image_boxes.csv (one line per vehicle and photo). A 3D box
becomes the smallest upright rectangle around its corners in the photo, so it's a little larger than
the car. Boxes that are hard to judge get counts = 0: less than 40% visible, or lower than 25 pixels.

nuScenes' license also applies to the CSV files this script writes (see extract_lead_car.py).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from extract_lead_car import rotation

WIDTH, HEIGHT, MIN_HEIGHT = 1600, 900, 25
NEAR = 0.1  # m: what's closer to the camera, or behind it, is cut off
WANTED = ("vehicle.car", "vehicle.truck", "vehicle.bus", "vehicle.trailer", "vehicle.construction", "vehicle.emergency")
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def corners(annotation):
    w, l, h = annotation["size"]
    c = np.array([[x * l / 2, y * w / 2, z * h / 2] for z in (-1, 1) for x, y in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
    return c @ rotation(annotation["rotation"]).T + annotation["translation"]


def to_camera(points, pose, mount):
    """From the ground to the car to the camera: x to the right, y down, z ahead."""
    on_car = (points - pose["translation"]) @ rotation(pose["rotation"])
    return (on_car - mount["translation"]) @ rotation(mount["rotation"])


def to_pixels(points, mount):
    p = points @ np.array(mount["camera_intrinsic"]).T
    return p[:, :2] / p[:, 2:]


def rectangle(annotation, pose, mount):
    c = to_camera(corners(annotation), pose, mount)
    ahead = c[:, 2] > NEAR
    points = list(c[ahead])
    for i, j in EDGES:
        if ahead[i] != ahead[j]:  # this edge passes the camera: cut it
            points.append(c[i] + (NEAR - c[i, 2]) / (c[j, 2] - c[i, 2]) * (c[j] - c[i]))
    if not points:
        return None
    p = to_pixels(np.array(points), mount)
    left, top = np.maximum(p.min(axis=0), 0)
    right, bottom = np.minimum(p.max(axis=0), (WIDTH, HEIGHT))
    return (left, top, right, bottom) if right - left >= 2 and bottom - top >= 2 else None


class Photos:
    def __init__(self, root, key_frames_only=True):
        def table(name):
            return {r["token"]: r for r in json.loads((root / "v1.0-mini" / f"{name}.json").read_text())}

        self.samples, self.poses, self.mounts = (table(n) for n in ("sample", "ego_pose", "calibrated_sensor"))
        sensors, instances, categories = (table(n) for n in ("sensor", "instance", "category"))
        self.scenes = table("scene")
        self.channel = lambda d: sensors[self.mounts[d["calibrated_sensor_token"]]["sensor_token"]]["channel"]
        self.kind = lambda a: categories[instances[a["instance_token"]]["category_token"]]["name"]
        self.boxes = {}
        for a in table("sample_annotation").values():
            self.boxes.setdefault(a["sample_token"], []).append(a)
        self.data = list(table("sample_data").values())
        self.photos = [d for d in self.data if d["fileformat"] == "jpg" and (d["is_key_frame"] or not key_frames_only)]
        self.photos.sort(key=lambda d: (self.scene(d), d["timestamp"]))

    def scene(self, d):
        return self.scenes[self.samples[d["sample_token"]]["scene_token"]]["name"]


def main(root, out):
    p = Photos(root)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "images.csv").open("w", newline="") as f, (out / "image_boxes.csv").open("w", newline="") as g:
        images, boxes = csv.writer(f, lineterminator="\n"), csv.writer(g, lineterminator="\n")
        images.writerow(["image", "scene", "camera", "sample_time_us", "file"])
        boxes.writerow(["image", "counts", "left", "top", "right", "bottom", "distance", "object"])
        for i, d in enumerate(p.photos):
            images.writerow([i, p.scene(d), p.channel(d), p.samples[d["sample_token"]]["timestamp"], d["filename"]])
            pose, mount = p.poses[d["ego_pose_token"]], p.mounts[d["calibrated_sensor_token"]]
            for a in p.boxes.get(d["sample_token"], []):
                box = rectangle(a, pose, mount) if p.kind(a).startswith("vehicle.") else None
                if box is None:
                    continue
                # No shift in time: the camera takes its photo when the lidar beam passes by, and the boxes are made
                # from what that beam saw.
                counts = p.kind(a).startswith(WANTED) and int(a["visibility_token"]) >= 2 and box[3] - box[1] >= MIN_HEIGHT
                distance = np.hypot(*(np.array(a["translation"]) - pose["translation"])[:2])
                boxes.writerow([i, int(counts), *(f"{v:.1f}" for v in box), f"{distance:.1f}", a["instance_token"]])
    print(f"{len(p.photos)} photos -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
