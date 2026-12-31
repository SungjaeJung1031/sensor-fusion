#!/usr/bin/env python3
"""Check the way from radar coordinates to the ground against the dataset itself.

    python3 tools/check_frames.py /path/to/nuscenes

Every annotated box says how many radar returns it contains. This script counts them again: read the
files, move the returns to the ground, look into the boxes. Then it repeats that with one mistake at
a time. It also measures what the time between the sensors and between the annotations means.
"""
import json
import sys
from pathlib import Path

import numpy as np

from extract_lead_car import Track, read_returns, rotation


def xyzw_by_mistake(q):
    return rotation([q[3], q[0], q[1], q[2]])


def recount(root, tables, mistake=None):
    """For every annotated box: the dataset's number of returns inside, and ours."""
    samples, poses, mounts, sensors, annotations, data = tables
    channel = lambda d: sensors[mounts[d["calibrated_sensor_token"]]["sensor_token"]]["channel"]
    keys = [d for d in data if d["is_key_frame"]]
    lidar_pose = {d["sample_token"]: poses[d["ego_pose_token"]] for d in keys if channel(d) == "LIDAR_TOP"}
    turn = xyzw_by_mistake if mistake == "quaternion read as x, y, z, w" else rotation

    ground = {}
    for d in keys:
        if not channel(d).startswith("RADAR"):
            continue
        p = read_returns(root / d["filename"])
        if mistake == "returns marked as invalid left out":
            p = p[p["invalid_state"] == 0]
        p = np.c_[p["x"], p["y"], p["z"]].astype(float)
        mount, pose = mounts[d["calibrated_sensor_token"]], poses[d["ego_pose_token"]]
        if mistake == "own position from the lidar's time":
            pose = lidar_pose[d["sample_token"]]
        if mistake != "sensor's mounting ignored":
            p = p @ turn(mount["rotation"]).T + mount["translation"]
        p = p @ turn(pose["rotation"]).T + pose["translation"]
        ground.setdefault(d["sample_token"], []).append(p)
    ground = {k: np.vstack(v) for k, v in ground.items()}

    theirs, ours = [], []
    for a in annotations:
        local = (ground[a["sample_token"]] - a["translation"]) @ rotation(a["rotation"])
        width, length, height = a["size"]
        if mistake == "length and width swapped":
            width, length = length, width
        half = np.array([length, width, height]) / 2
        theirs.append(a["num_radar_pts"])
        ours.append(int(np.all(np.abs(local) <= half, axis=1).sum()))
    return np.array(theirs), np.array(ours)


def between_annotations(samples, annotations):
    """Leave out every second box of a moving object, and guess it from its neighbors."""
    by_object = {}
    for a in annotations:
        by_object.setdefault(a["instance_token"], []).append(a)
    held, line = [], []
    for boxes in by_object.values():
        if len(boxes) < 3:
            continue
        track = Track(boxes, samples)
        p, t = track.p[:, :2], track.t
        for i in range(1, len(t) - 1):
            speed = np.linalg.norm(p[i + 1] - p[i - 1]) / (t[i + 1] - t[i - 1])
            if speed < 5 or t[i + 1] - t[i - 1] > 1.2:
                continue
            w = (t[i] - t[i - 1]) / (t[i + 1] - t[i - 1])
            held.append(np.linalg.norm(p[i] - p[i - 1]))
            line.append(np.linalg.norm(p[i] - (1 - w) * p[i - 1] - w * p[i + 1]))
    return np.array(held), np.array(line)


def main(root):
    def table(name):
        return {r["token"]: r for r in json.loads((root / "v1.0-mini" / f"{name}.json").read_text())}

    samples, poses, mounts, sensors = (table(n) for n in ("sample", "ego_pose", "calibrated_sensor", "sensor"))
    annotations, data = list(table("sample_annotation").values()), list(table("sample_data").values())
    tables = samples, poses, mounts, sensors, annotations, data

    print(f"{'':42s} returns in boxes   boxes with the same count (of those with returns)")
    for mistake in (None, "quaternion read as x, y, z, w", "sensor's mounting ignored", "own position from the lidar's time",
                    "length and width swapped", "returns marked as invalid left out"):
        theirs, ours = recount(root, tables, mistake)
        some = theirs > 0
        print(f"{mistake or 'all steps':42s} {ours.sum():6d} of {theirs.sum():6d}   {np.mean(ours[some] == theirs[some]):6.1%}"
              f"   all boxes {np.mean(ours == theirs):6.1%}")

    channel = lambda d: sensors[mounts[d["calibrated_sensor_token"]]["sensor_token"]]["channel"]
    print("\nms after the lidar, in the same sample: earliest, median, latest")
    offsets = {}
    for d in data:
        if d["is_key_frame"]:
            offsets.setdefault(channel(d), []).append((d["timestamp"] - samples[d["sample_token"]]["timestamp"]) / 1e3)
    for name, v in sorted(offsets.items(), key=lambda kv: np.median(kv[1])):
        print(f"{name:18s} {min(v):6.1f} {np.median(v):6.1f} {max(v):6.1f}")

    held, line = between_annotations(samples, annotations)
    print(f"\nboxes of objects faster than 5 m/s, guessed from the ones 0.5 s before and after: {len(held)}")
    print(f"previous box kept: {held.mean():.2f} m off, line between the neighbors: {line.mean():.2f} m (95% below {np.quantile(line, .95):.2f} m)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
