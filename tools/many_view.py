#!/usr/bin/env python3
"""Turn the trace of many_cars into the data for the animation in the blog post.

    build/many_cars data/scenes scene-1077 --trace data/many_trace.csv
    python3 tools/many_view.py data/scenes scene-1077 data/many_trace.csv out/many.json

Every second turn of the radars is kept, and only what is near the own car. nuScenes' license
applies to the output (see extract_lead_car.py).
"""
import json
import sys
from pathlib import Path

import numpy as np

from tracking_view import CREDIT
from why_missed import MATCH, MIN_SPEED, NEAR, read, scan_starts

VIEW_X, VIEW_Y = 62, 26  # m ahead and behind, to each side


def frames(folder, name, trace):
    r, objects, tracks = read(f"{folder}/{name}_returns.csv"), read(f"{folder}/{name}_objects.csv"), read(trace)
    starts = np.r_[scan_starts(r), len(r)]
    front = [i for i in range(len(starts) - 1) if r["radar"][starts[i]] == 0]
    times = {int(k): objects[objects["object"] == k] for k in np.unique(objects["object"])}
    for first, end in list(zip(front, front[1:]))[::2]:
        a = r[starts[end]]
        t, c, s = a["time_s"], np.cos(a["own_yaw"]), np.sin(a["own_yaw"])
        see = lambda x, y: ((x - a["own_x"]) * c + (y - a["own_y"]) * s, (y - a["own_y"]) * c - (x - a["own_x"]) * s)
        q = r[starts[first]:starts[end]]
        q = q[q["range_m"] > 0]
        d = q["radar_yaw"] + q["angle_rad"]
        x, y = see(q["radar_x"] + q["range_m"] * np.cos(d), q["radar_y"] + q["range_m"] * np.sin(d))
        speed = np.abs(q["rate_mps"] + q["radar_vx"] * np.cos(d) + q["radar_vy"] * np.sin(d))
        used = (q["moving"] == 1) & (q["clear"] == 1) & (speed > 1)
        inside = (np.abs(x) < VIEW_X) & (np.abs(y) < VIEW_Y)
        now = tracks[tracks["scan"] == end]
        tx, ty = see(now["x"], now["y"])
        cars, hit = [], np.zeros(len(now), bool)
        for o in times.values():
            if not o["time_s"][0] <= t <= o["time_s"][-1]:
                continue
            at = {k: float(np.interp(t, o["time_s"], o[k])) for k in ("x", "y", "yaw", "vx", "vy")}
            near = np.hypot(now["x"] - at["x"], now["y"] - at["y"]) < max(MATCH, o["length"][0] / 2 + 1)
            hit |= near
            if o["vehicle"][0] and np.hypot(at["vx"], at["vy"]) > MIN_SPEED:
                cx, cy = see(at["x"], at["y"])
                if abs(cx) < VIEW_X + 3 and abs(cy) < VIEW_Y + 3 and np.hypot(cx, cy) < NEAR:
                    cars.append((cx, cy, at["yaw"] - a["own_yaw"], o["length"][0], o["width"][0], bool(near.any())))
        yield {"t": float(t), "own": (a["own_x"], a["own_y"], a["own_yaw"]), "still": (x[inside & ~used], y[inside & ~used]),
               "used": (x[inside & used], y[inside & used]), "cars": cars,
               "tracks": [(int(k["track"]), k["x"], k["y"], k["vx"], k["vy"], bool(h)) for k, h, u, v in zip(now, hit, tx, ty)
                          if abs(u) < VIEW_X and abs(v) < VIEW_Y and np.hypot(u, v) < NEAR]}


def main(folder, name, trace, out):
    half = lambda v: [round(round(float(k) * 2) / 2, 1) for p in zip(*v) for k in p]
    r = lambda v, digits=1: [round(float(k), digits) for k in v]
    data = [{"t": round(f["t"], 2), "own": r(f["own"], 2), "still": half(f["still"]), "used": half(f["used"]),
             "cars": [[*r(k[:2]), round(float(k[2]), 2), *r(k[3:5]), int(k[5])] for k in f["cars"]],
             "tracks": [[k[0], *r(k[1:5]), int(k[5])] for k in f["tracks"]]} for f in frames(folder, name, trace)]
    out.write_text(json.dumps({"credit": CREDIT, "frames": data}, separators=(",", ":")))


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]))
