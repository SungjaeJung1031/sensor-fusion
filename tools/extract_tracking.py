#!/usr/bin/env python3
"""Extract the lead car's range, angle and rate, and the radar's own motion, into a CSV.

    python3 tools/extract_tracking.py /path/to/nuscenes data/tracking.csv

Positions are on the ground, in meters from where the radar was at the first scan. Angles are in
radians, counterclockwise. The reference is the middle of the rear face of the annotated box.

nuScenes' license also applies to the CSV this script writes (see extract_lead_car.py).
"""
import csv
import sys
from pathlib import Path

import numpy as np

from extract_lead_car import Drive

COLUMNS = ["time_s", "range_m", "angle_rad", "rate_mps", "own_x", "own_y", "own_yaw", "own_vx", "own_vy",
           "true_x", "true_y", "true_vx", "true_vy", "box_yaw"]


def main(root, out):
    drive = Drive(root)
    scans = [s for s in drive.scans if drive.nearest_on_car(s) is not None]
    t = np.array([s["timestamp"] for s in scans]) / 1e6
    place, yaw = [], []
    for s in scans:
        to_global = drive.frames(s)[0]
        here, ahead = to_global(np.zeros(3)), to_global(np.array([1.0, 0.0, 0.0]))
        place.append(here[:2])
        yaw.append(np.arctan2(*(ahead - here)[1::-1]))
    place, yaw = np.array(place), np.unwrap(yaw)
    start = place[0]

    # The radar's velocity from its last two positions; a real system would read it from the car.
    velocity = np.diff(place, axis=0) / np.diff(t)[:, None]
    velocity = np.vstack([velocity[:1], velocity])

    measured, rear, box_yaw = [], [], []
    for s, now in zip(scans, t):
        p = drive.nearest_on_car(s)[0]
        r = np.hypot(p["x"], p["y"])
        measured.append((r, np.arctan2(p["y"], p["x"]), (p["vx"] * p["x"] + p["vy"] * p["y"]) / r))
        center, ahead = drive.car.at(now)
        rear.append((center - ahead * drive.car.length / 2)[:2])
        box_yaw.append(np.interp(now, drive.car.t, drive.car.yaw))
    rear = np.array(rear)

    # The annotations have no velocity: take the slope between the two annotated frames per second.
    frames = drive.car.t
    slope = [np.gradient(np.interp(frames, t, rear[:, i]), frames) for i in range(2)]
    true_v = np.column_stack([np.interp(t, frames, v) for v in slope])

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for row in np.column_stack([t - t[0], measured, place - start, yaw, velocity, rear - start, true_v, box_yaw]):
            w.writerow([f"{v:.5f}" for v in row])
    print(f"{len(t)} radar scans -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
