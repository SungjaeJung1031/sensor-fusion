#!/usr/bin/env python3
"""Extract an oncoming car, as seen by all five radars, from the nuScenes mini split into a CSV.

    python3 tools/extract_passing_car.py /path/to/nuscenes data/passing_car.csv [car]

Without [car], the start of an instance token, it takes the car of the blog post. Others in the same
scene are 38fdf3, 7bb459 and b8ee9c.

One row per radar scan, in the order of time, also when the scan doesn't show the car (range 0).
Positions are on the ground, in meters from the own car's place at the first row, in radians
counterclockwise. The reference is the center of the annotated box.

nuScenes' license also applies to the CSV this script writes (see extract_lead_car.py).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from extract_lead_car import SCENE, Track, read_returns, rotation, yaw_of

CAR = "124d05"
COLUMNS = ["time_s", "radar", "mount_x", "mount_y", "mount_yaw", "own_x", "own_y", "own_yaw", "own_vx", "own_vy",
           "own_turn", "range_m", "angle_rad", "rate_mps", "clear", "true_x", "true_y", "true_vx", "true_vy", "box_yaw"]
RADARS = ["RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"]
STANDING = (1, 3)  # dyn_prop: the radar itself says that the thing doesn't move
UNAMBIGUOUS = 3    # ambig_state


def main(root, out, name):
    def table(name):
        rows = json.loads((root / "v1.0-mini" / f"{name}.json").read_text())
        return {r["token"]: r for r in rows}

    samples, poses, mounts, sensors = (table(n) for n in ("sample", "ego_pose", "calibrated_sensor", "sensor"))
    scene = next(s for s in table("scene").values() if s["name"] == SCENE)
    car = Track([a for a in table("sample_annotation").values() if a["instance_token"].startswith(name)], samples)
    channel = lambda d: sensors[mounts[d["calibrated_sensor_token"]]["sensor_token"]]["channel"]
    scans = [d for d in table("sample_data").values()
             if channel(d) in RADARS and samples[d["sample_token"]]["scene_token"] == scene["token"]]
    scans.sort(key=lambda d: d["timestamp"])

    # The own car at every radar scan of the scene.
    own_t = np.array([d["timestamp"] for d in scans]) / 1e6
    own = np.array([[*poses[d["ego_pose_token"]]["translation"][:2], yaw_of(poses[d["ego_pose_token"]]["rotation"])]
                    for d in scans])
    own[:, 2] = np.unwrap(own[:, 2])
    own_at = lambda t: np.array([np.interp(t, own_t, own[:, i]) for i in range(3)])

    begin = car.t[0]
    start = own_at(begin)[:2]
    true_v = np.gradient(car.p[:, :2], car.t, axis=0)
    rows = []
    for d in scans:
        t = d["timestamp"] / 1e6
        if not begin <= t <= car.t[-1]:
            continue
        pose, mount = poses[d["ego_pose_token"]], mounts[d["calibrated_sensor_token"]]
        to_global, to_ego = rotation(pose["rotation"]), rotation(mount["rotation"])
        p = read_returns(root / d["filename"])
        p = p[(p["invalid_state"] == 0) & ~np.isin(p["dyn_prop"], STANDING)]
        xyz = (np.c_[p["x"], p["y"], p["z"]] @ to_ego.T + mount["translation"]) @ to_global.T + pose["translation"]
        center, ahead = car.at(t)
        lon, lat = (xyz - center) @ ahead, (xyz - center) @ np.array([-ahead[1], ahead[0], 0.0])
        inside = np.flatnonzero((np.abs(lon) < car.length / 2 + 1.0) & (np.abs(lat) < car.width / 2 + 0.5))
        measured = (0.0, 0.0, 0.0, 0)
        if len(inside):
            r = np.hypot(p["x"], p["y"])
            i = inside[r[inside].argmin()]
            measured = (r[i], np.arctan2(p["y"][i], p["x"][i]),
                        (p["vx"][i] * p["x"][i] + p["vy"][i] * p["y"][i]) / r[i],
                        int(p["ambig_state"][i] == UNAMBIGUOUS))
        now, before = own_at(t), own_at(t - 0.075)
        rows.append([t - begin, RADARS.index(channel(d)), *mount["translation"][:2], yaw_of(mount["rotation"]),
                     *(now[:2] - start), now[2], *((now - before) / 0.075), *measured, *(center[:2] - start),
                     *(np.interp(t, car.t, true_v[:, i]) for i in range(2)), np.arctan2(ahead[1], ahead[0])])

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for row in rows:
            w.writerow([str(v) if isinstance(v, int) else f"{v:.5f}" for v in row])
    print(f"{len(rows)} radar scans, {sum(r[11] > 0 for r in rows)} with the car -> {out}")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) == 4 else CAR)
