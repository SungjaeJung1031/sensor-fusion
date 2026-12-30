#!/usr/bin/env python3
"""Extract all radar returns and all annotated objects of the nuScenes mini scenes into CSV files.

    python3 tools/extract_scene.py /path/to/nuscenes data/scenes [scene ...]

Writes NAME_returns.csv and NAME_objects.csv for each scene. Positions are on the ground, in meters
from the own car's place at the first scan. Without scene names, it takes all of them.

nuScenes' license also applies to the CSV files this script writes (see extract_lead_car.py).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from extract_lead_car import Track, read_returns, rotation, yaw_of

RADARS = ["RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"]
MOVING = (0, 2, 6)  # dyn_prop: moving, oncoming, crossing
UNAMBIGUOUS = 3     # ambig_state
MAX_RANGE = 100.0   # m


def is_motor_vehicle(category):
    return category.startswith("vehicle.") and "bicycle" not in category


def write(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for row in rows:
            w.writerow([str(v) if isinstance(v, (int, np.integer)) else f"{v:.4f}" for v in row])


def main(root, out, names):
    def table(name):
        rows = json.loads((root / "v1.0-mini" / f"{name}.json").read_text())
        return {r["token"]: r for r in rows}

    samples, poses, mounts, sensors = (table(n) for n in ("sample", "ego_pose", "calibrated_sensor", "sensor"))
    annotations, instances, categories = (table(n) for n in ("sample_annotation", "instance", "category"))
    data = table("sample_data").values()
    channel = lambda d: sensors[mounts[d["calibrated_sensor_token"]]["sensor_token"]]["channel"]

    for scene in table("scene").values():
        if names and scene["name"] not in names:
            continue
        scans = [d for d in data if samples[d["sample_token"]]["scene_token"] == scene["token"] and channel(d) in RADARS]
        scans.sort(key=lambda d: d["timestamp"])
        t = np.array([d["timestamp"] for d in scans]) / 1e6
        own = np.array([[*poses[d["ego_pose_token"]]["translation"][:2], yaw_of(poses[d["ego_pose_token"]]["rotation"])]
                        for d in scans])
        own[:, 2] = np.unwrap(own[:, 2])
        own_at = lambda s: np.array([np.interp(s, t, own[:, i]) for i in range(3)])
        begin, start = t[0], own[0, :2].copy()

        rows = []
        for d, now in zip(scans, t):
            here, dt = own_at(now), 0.075
            before, after = (now - dt, now) if now - dt > begin else (now, now + dt)
            vx, vy, turn = (own_at(after) - own_at(before)) / dt
            mount = mounts[d["calibrated_sensor_token"]]
            c, s = np.cos(here[2]), np.sin(here[2])
            x, y = (mount["translation"][0] * c - mount["translation"][1] * s,
                    mount["translation"][0] * s + mount["translation"][1] * c)
            scan = [now - begin, RADARS.index(channel(d)), *(here[:2] - start), here[2], here[0] - start[0] + x,
                    here[1] - start[1] + y, here[2] + yaw_of(mount["rotation"]), vx - turn * y, vy + turn * x]
            p = read_returns(root / d["filename"])
            r = np.hypot(p["x"], p["y"])
            keep = np.flatnonzero((p["invalid_state"] == 0) & (r < MAX_RANGE) & (r > 0.5))
            for i in keep:
                rows.append([*scan, r[i], np.arctan2(p["y"][i], p["x"][i]),
                             (p["vx"][i] * p["x"][i] + p["vy"][i] * p["y"][i]) / r[i],
                             int(p["dyn_prop"][i] in MOVING), int(p["ambig_state"][i] == UNAMBIGUOUS)])
            if len(keep) == 0:
                rows.append([*scan, 0.0, 0.0, 0.0, 0, 0])  # keeps the scan
        write(out / f"{scene['name']}_returns.csv",
              ["time_s", "radar", "own_x", "own_y", "own_yaw", "radar_x", "radar_y", "radar_yaw", "radar_vx", "radar_vy",
               "range_m", "angle_rad", "rate_mps", "moving", "clear"], rows)

        by_object = {}
        for a in annotations.values():
            if samples[a["sample_token"]]["scene_token"] == scene["token"]:
                by_object.setdefault(a["instance_token"], []).append(a)
        rows = []
        for k, (token, boxes) in enumerate(sorted(by_object.items())):
            if len(boxes) < 2:
                continue
            boxes.sort(key=lambda a: samples[a["sample_token"]]["timestamp"])
            track = Track(boxes, samples)
            v = np.gradient(track.p[:, :2], track.t, axis=0)
            vehicle = int(is_motor_vehicle(categories[instances[token]["category_token"]]["name"]))
            for i, a in enumerate(boxes):
                rows.append([track.t[i] - begin, k, vehicle, *(track.p[i, :2] - start), track.yaw[i], *v[i], track.length,
                             track.width, int(a["num_radar_pts"])])
        rows.sort(key=lambda r: (r[0], r[1]))
        write(out / f"{scene['name']}_objects.csv",
              ["time_s", "object", "vehicle", "x", "y", "yaw", "vx", "vy", "length", "width", "radar_points"], rows)
        print(f"{scene['name']}: {len(scans)} scans, {len(by_object)} objects")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
