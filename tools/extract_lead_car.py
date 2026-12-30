#!/usr/bin/env python3
"""Extract one car, as seen by the front radar, from the nuScenes mini split into a CSV.

    python3 tools/extract_lead_car.py /path/to/nuscenes data/lead_car.csv

Columns: time_s, range_m, range_rate_mps (radar) and true_range_m, true_rate_mps (annotations).

The radar return is chosen with the annotated box: the nearest valid return inside it. A real
tracker doesn't have that box and must decide by itself which return belongs to which car.

nuScenes is licensed CC BY-NC-SA 4.0 with additional terms (https://www.nuscenes.org/terms-of-use).
They also apply to the CSV this script writes.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

SCENE = "scene-1077"
CAR = "ed634e"  # start of the instance token: the car ahead, visible for the whole scene

# Binary layout of one radar return, from the header of the .pcd files.
RETURN = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("dyn_prop", "i1"), ("id", "<i2"),
                   ("rcs", "<f4"), ("vx", "<f4"), ("vy", "<f4"), ("vx_comp", "<f4"),
                   ("vy_comp", "<f4"), ("quality", "i1"), ("ambig_state", "i1"), ("x_rms", "i1"),
                   ("y_rms", "i1"), ("invalid_state", "i1"), ("pdh0", "i1"), ("vx_rms", "i1"),
                   ("vy_rms", "i1")])


def rotation(q):
    """Rotation matrix of a unit quaternion (w, x, y, z)."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_returns(path):
    raw = path.read_bytes()
    marker = b"DATA binary\n"
    header, body = raw.split(marker, 1)
    count = next(int(l.split()[1]) for l in header.splitlines() if l.startswith(b"POINTS"))
    return np.frombuffer(body, RETURN, count)


def yaw_of(q):
    ahead = rotation(q)[:, 0]
    return np.arctan2(ahead[1], ahead[0])


class Track:
    """The annotated boxes of one object, interpolated between the two annotated frames per second."""

    def __init__(self, boxes, samples):
        boxes = sorted(boxes, key=lambda b: samples[b["sample_token"]]["timestamp"])
        self.t = np.array([samples[b["sample_token"]]["timestamp"] for b in boxes]) / 1e6
        self.p = np.array([b["translation"] for b in boxes])
        self.yaw = np.unwrap([yaw_of(b["rotation"]) for b in boxes])
        self.width, self.length, _ = boxes[0]["size"]

    def at(self, t):
        """Center and forward direction in global coordinates."""
        yaw = np.interp(t, self.t, self.yaw)
        center = np.array([np.interp(t, self.t, self.p[:, i]) for i in range(3)])
        return center, np.array([np.cos(yaw), np.sin(yaw), 0.0])


class Drive:
    """The front radar scans of the scene, and the annotated boxes in it."""

    def __init__(self, root):
        def table(name):
            rows = json.loads((root / "v1.0-mini" / f"{name}.json").read_text())
            return {r["token"]: r for r in rows}

        self.root = root
        samples, self.poses = table("sample"), table("ego_pose")
        self.mounts, sensors = table("calibrated_sensor"), table("sensor")
        scene = next(s for s in table("scene").values() if s["name"] == SCENE)

        by_object = {}
        for a in table("sample_annotation").values():
            if samples[a["sample_token"]]["scene_token"] == scene["token"]:
                by_object.setdefault(a["instance_token"], []).append(a)
        self.tracks = {k: Track(v, samples) for k, v in by_object.items()}
        self.car = next(t for k, t in self.tracks.items() if k.startswith(CAR))

        def is_front(d):
            sensor = self.mounts[d["calibrated_sensor_token"]]["sensor_token"]
            return sensors[sensor]["channel"] == "RADAR_FRONT"

        scans = [d for d in table("sample_data").values()
                 if samples[d["sample_token"]]["scene_token"] == scene["token"] and is_front(d)]
        scans.sort(key=lambda d: d["timestamp"])
        self.scans = [d for d in scans if self.car.t[0] <= d["timestamp"] / 1e6 <= self.car.t[-1]]

    def frames(self, scan):
        """Functions that turn radar coordinates into global ones and back."""
        pose, mount = self.poses[scan["ego_pose_token"]], self.mounts[scan["calibrated_sensor_token"]]
        to_global, to_ego = rotation(pose["rotation"]), rotation(mount["rotation"])

        def globally(p):
            return (p @ to_ego.T + mount["translation"]) @ to_global.T + pose["translation"]

        def from_radar(p):
            return ((np.asarray(p) - pose["translation"]) @ to_global - mount["translation"]) @ to_ego

        return globally, from_radar

    def returns(self, scan):
        p = read_returns(self.root / scan["filename"])
        return p[p["invalid_state"] == 0]

    def nearest_on_car(self, scan):
        """The nearest return on the car, and its position on the car: (ahead of, left of) center."""
        p = self.returns(scan)
        globally, _ = self.frames(scan)
        center, ahead = self.car.at(scan["timestamp"] / 1e6)
        d = globally(np.c_[p["x"], p["y"], p["z"]]) - center
        lon, lat = d @ ahead, d @ np.array([-ahead[1], ahead[0], 0.0])
        inside = (np.abs(lon) < self.car.length / 2 + 1.0) & (np.abs(lat) < self.car.width / 2 + 0.5)
        if not inside.any():
            return None
        i = np.flatnonzero(inside)[np.hypot(p["x"], p["y"])[inside].argmin()]
        return p[i], lon[i], lat[i]


def main(root, out):
    drive = Drive(root)
    rows = []
    for scan in drive.scans:
        found = drive.nearest_on_car(scan)
        if found is None:
            continue
        p = found[0]
        t = scan["timestamp"] / 1e6
        r = np.hypot(p["x"], p["y"])
        rate = (p["vx"] * p["x"] + p["vy"] * p["y"]) / r

        # The middle of the rear face of the box, as seen from the radar.
        center, ahead = drive.car.at(t)
        rear = drive.frames(scan)[1](center - ahead * drive.car.length / 2)
        rows.append((t - drive.car.t[0], r, rate, np.hypot(rear[0], rear[1])))

    rows = np.array(rows)
    # The annotations have no velocity. Take the slope of the true range between annotated frames.
    frame_t = drive.car.t - drive.car.t[0]
    slope = np.gradient(np.interp(frame_t, rows[:, 0], rows[:, 3]), frame_t)
    true_rate = np.interp(rows[:, 0], frame_t, slope)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "range_m", "range_rate_mps", "true_range_m", "true_rate_mps"])
        for row, v in zip(rows, true_rate):
            w.writerow([f"{x:.4f}" for x in (*row, v)])
    print(f"{len(rows)} radar scans, {rows[-1, 0] - rows[0, 0]:.1f} s -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
