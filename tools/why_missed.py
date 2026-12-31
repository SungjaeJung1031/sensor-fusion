#!/usr/bin/env python3
"""For every moving car near the own car: was it tracked, and what did the radars see of it?

    build/many_cars data/scenes scene-1077 --trace trace.csv
    python3 tools/why_missed.py data/scenes scene-1077 trace.csv [more pairs of scene and trace]
"""
import collections
import sys

import numpy as np

NEAR, MIN_SPEED, MATCH, WARM_UP = 60.0, 1.5, 3.0, 1.0  # as in apps/many_cars.cpp
ENOUGH = 6         # scans, as many as a track needs to be confirmed


def read(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def scan_starts(returns):
    return np.flatnonzero(np.r_[True, (np.diff(returns["time_s"]) != 0) | (np.diff(returns["radar"]) != 0)])


def scene(folder, name, trace):
    """For every moving car near the own car: time, number of the object, what the radars saw, tracked or not."""
    r, objects, tracks = read(f"{folder}/{name}_returns.csv"), read(f"{folder}/{name}_objects.csv"), read(trace)
    starts = scan_starts(r)
    direction = r["radar_yaw"] + r["angle_rad"]
    x, y = r["radar_x"] + r["range_m"] * np.cos(direction), r["radar_y"] + r["range_m"] * np.sin(direction)
    speed = np.abs(r["rate_mps"] + r["radar_vx"] * np.cos(direction) + r["radar_vy"] * np.sin(direction))
    for t in np.unique(objects["time_s"]):
        if t < WARM_UP:
            continue
        i = np.searchsorted(r["time_s"][starts], t, side="right") - 1
        own_x, own_y = r["own_x"][starts[i]], r["own_y"][starts[i]]
        now = tracks[tracks["scan"] == i]
        last_second = (r["time_s"] > t - 1) & (r["time_s"] <= t) & (r["range_m"] > 0)
        for o in objects[objects["time_s"] == t]:
            if not o["vehicle"] or np.hypot(o["vx"], o["vy"]) <= MIN_SPEED or np.hypot(o["x"] - own_x, o["y"] - own_y) >= NEAR:
                continue
            tracked = np.any(np.hypot(now["x"] - o["x"], now["y"] - o["y"]) < max(MATCH, o["length"] / 2 + 1))
            # The returns inside the car's box, wherever the car was when they were measured.
            back = r["time_s"][last_second] - t
            dx, dy = x[last_second] - o["x"] - o["vx"] * back, y[last_second] - o["y"] - o["vy"] * back
            c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
            inside = (np.abs(dx * c + dy * s) < o["length"] / 2 + 1) & (np.abs(dy * c - dx * s) < o["width"] / 2 + 1)
            clear, moving = r["clear"][last_second] == 1, r["moving"][last_second] == 1
            usable = inside & clear & moving & (speed[last_second] > 1)
            scans = len(np.unique(back[usable]))
            seen = ("enough usable scans" if scans >= ENOUGH else "a few usable scans" if scans else
                    "only ambiguous rates" if np.any(inside & ~clear) else "only returns that seem to stand still" if inside.any()
                    else "no returns")
            yield t, int(o["object"]), seen, bool(tracked)


if __name__ == "__main__":
    if len(sys.argv) < 4 or len(sys.argv) % 2:
        sys.exit(__doc__)
    total = collections.defaultdict(lambda: {True: 0, False: 0})
    for name, trace in zip(sys.argv[2::2], sys.argv[3::2]):
        for _, _, seen, tracked in scene(sys.argv[1], name, trace):
            total[seen][tracked] += 1
    for seen, n in sorted(total.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"{seen:40s} tracked {n[True]:4d} of {n[True] + n[False]:4d}")
