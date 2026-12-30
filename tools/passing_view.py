#!/usr/bin/env python3
"""Turn the trace of five_radars into the data for the animation in the blog post.

    build/five_radars data/passing_car.csv data/passing_trace.csv
    python3 tools/passing_view.py data/passing_car.csv data/passing_trace.csv out/passing.json

The map is turned so that the own car drives to the right. nuScenes' license applies to the output
(see extract_lead_car.py).
"""
import json
import sys
from pathlib import Path

import numpy as np

from tracking_view import CREDIT, read

LENGTH, WIDTH = 4.897, 2.235  # m, the annotated box


def main(car, trace, out):
    points = read(trace)
    scans = read(car)[-len(points):]  # the trace begins with the first scan that shows the car
    road = scans[-1]["own_yaw"]
    c, s = np.cos(-road), np.sin(-road)
    turn = np.array([[c, -s], [s, c]])
    r = lambda v, digits=2: [round(float(x), digits) for x in v]
    mounts = {int(z["radar"]): r([z["mount_x"], z["mount_y"], z["mount_yaw"]]) for z in scans}
    frames = []
    for z, p in zip(scans, points):
        assert abs(z["time_s"] - p["t"]) < 1e-3
        cov = turn @ np.array([[p["pxx"], p["pxy"]], [p["pxy"], p["pyy"]]]) @ turn.T
        frame = {"t": round(z["time_s"], 3), "radar": int(z["radar"]),
                 "own": r([*(turn @ [z["own_x"], z["own_y"]]), z["own_yaw"] - road]),
                 "car": r([*(turn @ [z["true_x"], z["true_y"]]), z["box_yaw"] - road]),
                 "all": r([*(turn @ [p["x"], p["y"]]), p["error"]]), "cov": r([cov[0, 0], cov[0, 1], cov[1, 1]], 3),
                 "front": r([*(turn @ [p["front_x"], p["front_y"]]), p["front_error"]]),
                 "naive": r([*(turn @ [p["naive_x"], p["naive_y"]]), p["naive_error"]])}
        if z["range_m"] > 0:
            mx, my, yaw = z["mount_x"], z["mount_y"], z["own_yaw"]
            at = [z["own_x"] + mx * np.cos(yaw) - my * np.sin(yaw), z["own_y"] + mx * np.sin(yaw) + my * np.cos(yaw)]
            a = yaw + z["mount_yaw"] + z["angle_rad"]
            frame["spot"] = r(turn @ [at[0] + z["range_m"] * np.cos(a), at[1] + z["range_m"] * np.sin(a)])
        frames.append(frame)
    out.write_text(json.dumps({"credit": CREDIT, "length": LENGTH, "width": WIDTH,
                               "mounts": [mounts[k] for k in sorted(mounts)], "frames": frames}, separators=(",", ":")))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
