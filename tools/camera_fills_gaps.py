#!/usr/bin/env python3
"""Which of the moving cars that the radar tracker missed does the camera see?

    build/judge_cars data/images.csv data/image_boxes.csv data/found.csv --list data/cars.csv
    python3 tools/camera_fills_gaps.py /path/to/nuscenes data 0.39 scene-1077 trace.csv [more pairs of scene and trace]

0.39 is the minimum score that judge_cars chose. The traces come from many_cars (see why_missed.py).
"""
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

import why_missed


def main(root, data, min_score, pairs):
    def table(name):
        return {r["token"]: r for r in json.loads((root / "v1.0-mini" / f"{name}.json").read_text())}

    samples, scenes = table("sample"), {s["name"]: s["token"] for s in table("scene").values()}
    images = list(csv.DictReader((data / "images.csv").open()))
    best = collections.defaultdict(float)  # by time of the sample and object: the score in the best photo
    for r in csv.DictReader((data / "cars.csv").open()):
        key = int(images[int(r["image"])]["sample_time_us"]), r["object"]
        best[key] = max(best[key], float(r["score"]))
    shown = set(best)  # large and visible enough in at least one photo

    objects = collections.defaultdict(set)
    for a in table("sample_annotation").values():
        objects[samples[a["sample_token"]]["scene_token"]].add(a["instance_token"])

    count = collections.defaultdict(collections.Counter)
    for name, trace in pairs:
        token = scenes[name]
        tokens = sorted(objects[token])  # the numbering of extract_scene.py
        times = sorted(s["timestamp"] for s in samples.values() if s["scene_token"] == token)
        listed = np.unique(why_missed.read(data / "scenes" / f"{name}_objects.csv")["time_s"])
        assert len(times) == len(listed) and np.allclose(np.diff(times) / 1e6, np.diff(listed), atol=1e-3)
        when = dict(zip(listed, times))
        for t, k, seen, tracked in why_missed.scene(data / "scenes", name, trace):
            key = when[t], tokens[k]
            for row in ("all", "tracked by radar" if tracked else "missed by radar", seen):
                count[row]["cars"] += 1
                count[row]["radar"] += tracked
                count[row]["in a photo"] += key in shown
                count[row]["camera"] += best[key] >= min_score
                count[row]["either"] += tracked or best[key] >= min_score
    for row, c in count.items():
        print(f"{row:40s} " + "  ".join(f"{k} {c[k]:4d}" for k in ("cars", "radar", "in a photo", "camera", "either")))


if __name__ == "__main__":
    if len(sys.argv) < 6 or len(sys.argv) % 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), list(zip(sys.argv[4::2], sys.argv[5::2])))
