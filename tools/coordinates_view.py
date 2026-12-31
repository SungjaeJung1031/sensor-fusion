#!/usr/bin/env python3
"""Prepare the animation of radar returns in three coordinate systems.

    python3 tools/coordinates_view.py /path/to/nuscenes data/coordinates.json

Returns of standing things from all five radars, 8 s in a parking lot, each in the coordinates of the
radar that measured it. The mounting places and the own positions are included, so that the page can
do the changes itself. nuScenes' license also applies to the file (see extract_lead_car.py).
"""
import json
import sys
from pathlib import Path

import numpy as np

from extract_lead_car import read_returns, yaw_of
from extract_scene import RADARS, is_motor_vehicle

SCENE, SECONDS, REACH = "scene-0916", 8.0, 50.0
STANDING = (1, 3)  # dyn_prop


def main(root, out):
    def table(name):
        return {r["token"]: r for r in json.loads((root / "v1.0-mini" / f"{name}.json").read_text())}

    samples, poses, mounts, sensors = (table(n) for n in ("sample", "ego_pose", "calibrated_sensor", "sensor"))
    instances, categories = table("instance"), table("category")
    scene = next(s for s in table("scene").values() if s["name"] == SCENE)
    channel = lambda d: sensors[mounts[d["calibrated_sensor_token"]]["sensor_token"]]["channel"]
    scans = [d for d in table("sample_data").values()
             if samples[d["sample_token"]]["scene_token"] == scene["token"] and channel(d) in RADARS]
    scans.sort(key=lambda d: d["timestamp"])
    begin = scans[0]["timestamp"]
    scans = [d for d in scans if d["timestamp"] - begin < SECONDS * 1e6]

    first = poses[scans[0]["ego_pose_token"]]
    start, c, s = np.array(first["translation"][:2]), np.cos(yaw_of(first["rotation"])), np.sin(yaw_of(first["rotation"]))
    local = lambda p: (np.array(p[:2]) - start) @ np.array([[c, -s], [s, c]])  # x: the first direction of the car
    turn = lambda q: float(np.angle(np.exp(1j * (yaw_of(q) - yaw_of(first["rotation"])))))

    places, frames = [None] * 5, []
    for d in scans:
        mount, pose, radar = mounts[d["calibrated_sensor_token"]], poses[d["ego_pose_token"]], RADARS.index(channel(d))
        places[radar] = [*(round(v, 3) for v in mount["translation"][:2]), round(float(yaw_of(mount["rotation"])), 4)]
        p = read_returns(root / d["filename"])
        p = p[(p["invalid_state"] == 0) & np.isin(p["dyn_prop"], STANDING) & (np.hypot(p["x"], p["y"]) < REACH)]
        frames.append({"t": round((d["timestamp"] - begin) / 1e6, 3), "radar": radar,
                       "own": [*(round(float(v), 2) for v in local(pose["translation"])), round(turn(pose["rotation"]), 4)],
                       "dm": [int(round(float(v) * 10)) for xy in zip(p["x"], p["y"]) for v in xy]})  # decimeters

    by_object = {}
    for a in table("sample_annotation").values():
        t = samples[a["sample_token"]]
        if t["scene_token"] == scene["token"] and t["timestamp"] - begin < SECONDS * 1e6:
            by_object.setdefault(a["instance_token"], []).append(a)
    cars = []
    for token, boxes in by_object.items():
        p = np.array([a["translation"][:2] for a in boxes])
        if is_motor_vehicle(categories[instances[token]["category_token"]]["name"]) and np.ptp(p, axis=0).max() < 0.5:
            a = boxes[0]
            cars.append([*(round(float(v), 2) for v in local(a["translation"])), round(turn(a["rotation"]), 3), a["size"][1], a["size"][0]])
    out.write_text(json.dumps({"credit": "Data: nuScenes (scene-0916), \u00a9 Motional, CC BY-NC-SA 4.0", "mounts": places,
                               "frames": frames, "cars": cars}, separators=(",", ":"), ensure_ascii=False))
    print(f"{len(frames)} scans, {sum(len(f['dm']) // 2 for f in frames)} returns, {len(cars)} standing vehicles, {out.stat().st_size / 1e3:.0f} kB -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
