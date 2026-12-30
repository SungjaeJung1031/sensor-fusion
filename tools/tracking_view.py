#!/usr/bin/env python3
"""Turn the tracker's trace into the data for the animation in the blog post.

    build/radar_tracker data/tracking.csv data/tracking_trace.csv
    python3 tools/tracking_view.py data/tracking.csv data/tracking_trace.csv out/track.json

The map is turned so that the road after the turn points to the right. nuScenes' license applies to
the output (see extract_lead_car.py).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

CREDIT = "Data: nuScenes (Motional), CC BY-NC-SA 4.0. Drawing derived from it, same license."
LENGTH, WIDTH = 4.582, 2.154  # m, the annotated box


def read(path):
    with open(path) as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def main(tracking, trace, out):
    scans, points = read(tracking), read(trace)
    road = next(s["own_yaw"] for s in scans if s["time_s"] > 5)
    c, s = np.cos(-road), np.sin(-road)
    turn = np.array([[c, -s], [s, c]])
    r = lambda v, digits=2: [round(float(x), digits) for x in v]
    frames = []
    for z, p in zip(scans, points):
        cov = turn @ np.array([[p["pxx"], p["pxy"]], [p["pxy"], p["pyy"]]]) @ turn.T
        frames.append({
            "t": round(z["time_s"], 3),
            "own": r([*(turn @ [z["own_x"], z["own_y"]]), z["own_yaw"] - road], 3),
            "radar": r(turn @ [p["raw_x"], p["raw_y"]]),
            "at": r(turn @ [p["x"], p["y"]]),
            "cov": r([cov[0, 0], cov[0, 1], cov[1, 1]], 4),
            "v": r(turn @ [p["vx"], p["vy"]]),
            "own_car_v": r(turn @ [p["own_vx"], p["own_vy"]]),
            "own_car_turn_v": r(turn @ [p["turn_vx"], p["turn_vy"]]),
            "rear": r(turn @ [z["true_x"], z["true_y"]]),
            "box_yaw": round(z["box_yaw"] - road, 3),
            "true_v": r(turn @ [z["true_vx"], z["true_vy"]])})
    out.write_text(json.dumps({"credit": CREDIT, "length": LENGTH, "width": WIDTH, "frames": frames},
                              separators=(",", ":")))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
