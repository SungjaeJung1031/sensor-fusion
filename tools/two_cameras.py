#!/usr/bin/env python3
"""Measure distances with two neighboring cameras, where their views overlap.

    python3 tools/two_cameras.py /path/to/nuscenes         # needs OpenCV; takes several minutes

Matches points between the photos of every second key frame, intersects their rays, and compares the points on
annotated cars with the nearest side of the car's box.
"""
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from extract_images import WANTED, Photos, rectangle
from extract_lead_car import rotation

AROUND = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT"]


class Camera:
    def __init__(self, p, d):
        self.pose, self.mount = p.poses[d["ego_pose_token"]], p.mounts[d["calibrated_sensor_token"]]
        self.k = np.array(self.mount["camera_intrinsic"])
        turn = rotation(self.pose["rotation"])
        self.turn = turn @ rotation(self.mount["rotation"])
        self.place = np.array(self.pose["translation"]) + turn @ np.array(self.mount["translation"])

    def rays(self, pixels):
        q = np.c_[(pixels - self.k[:2, 2]) / self.k[[0, 1], [0, 1]], np.ones(len(pixels))] @ self.turn.T
        return q / np.linalg.norm(q, axis=1)[:, None]

    def also_sees(self, other):
        """The part of this photo that lies in the view of the other camera, for distant things."""
        u, v = np.meshgrid(np.arange(8, 1600, 16), np.arange(8, 900, 16))
        q = self.rays(np.c_[u.ravel(), v.ravel()].astype(float)) @ other.turn @ other.k.T
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
        seen = (q[:, 2] > 0) & (x > -60) & (x < 1660) & (y > -60) & (y < 960)
        return cv2.resize((seen.reshape(u.shape) * 255).astype(np.uint8), (1600, 900), interpolation=cv2.INTER_NEAREST)


def side_of_box(a, place, ray):
    turn = rotation(a["rotation"])
    w, l, h = a["size"]
    start, along, half = (place - np.array(a["translation"])) @ turn, ray @ turn, np.array([l, w, h]) / 2
    with np.errstate(divide="ignore"):
        one, two = (-half - start) / along, (half - start) / along
    near, far = np.max(np.minimum(one, two)), np.min(np.maximum(one, two))
    return near if 0 < near < far else None


def main(root):
    p, sift = Photos(root), cv2.SIFT_create(4000)
    samples = defaultdict(dict)
    for d in p.photos:
        samples[d["sample_token"]][p.channel(d)] = d
    per_car, cars, cases = defaultdict(list), set(), []
    for token, photos in list(samples.items())[::2]:
        for a in p.boxes.get(token, []):
            if p.kind(a).startswith(WANTED) and int(a["visibility_token"]) >= 2:
                for d in photos.values():
                    box = rectangle(a, p.poses[d["ego_pose_token"]], p.mounts[d["calibrated_sensor_token"]])
                    if box and box[3] - box[1] >= 25:
                        cars.add((token, a["instance_token"]))
        for left, right in zip(AROUND, AROUND[1:] + AROUND[:1]):
            one, two = Camera(p, photos[left]), Camera(p, photos[right])
            pictures = [cv2.imread(str(root / photos[c]["filename"]), cv2.IMREAD_GRAYSCALE) for c in (left, right)]
            k1, f1 = sift.detectAndCompute(pictures[0], one.also_sees(two))
            k2, f2 = sift.detectAndCompute(pictures[1], two.also_sees(one))
            pairs = [] if f1 is None or f2 is None or len(k2) < 2 else cv2.BFMatcher().knnMatch(f1, f2, k=2)
            pairs = [(k1[a.queryIdx].pt, k2[a.trainIdx].pt) for a, b in (q for q in pairs if len(q) == 2) if a.distance < 0.75 * b.distance]
            cases.append(len(pairs))
            if not pairs:
                continue
            u1, u2 = (np.array([q[i] for q in pairs]) for i in range(2))
            r1, r2, between = one.rays(u1), two.rays(u2), two.place - one.place
            c = np.sum(r1 * r2, axis=1)  # where the two rays come closest to each other
            s = (r1 @ between - c * (r2 @ between)) / (1 - c * c)
            t = (c * (r1 @ between) - r2 @ between) / (1 - c * c)
            miss = np.linalg.norm(one.place + s[:, None] * r1 - two.place - t[:, None] * r2, axis=1)
            for i in np.flatnonzero((s > 2) & (s < 150) & (miss < 0.004 * s)):
                for a in p.boxes.get(token, []):
                    if (token, a["instance_token"]) not in cars:
                        continue
                    b1, b2 = rectangle(a, one.pose, one.mount), rectangle(a, two.pose, two.mount)
                    if b1 and b2 and b1[0] < u1[i, 0] < b1[2] and b1[1] < u1[i, 1] < b1[3] and b2[0] < u2[i, 0] < b2[2] and b2[1] < u2[i, 1] < b2[3]:
                        side = side_of_box(a, one.place, r1[i])
                        if side:
                            per_car[(token, a["instance_token"])].append((s[i], side))
    q = np.array([np.median(v, axis=0) for v in per_car.values() if len(v) >= 3])
    error = np.abs(q[:, 0] / q[:, 1] - 1)
    print(f"{len(cases)} pairs of photos, {np.median(cases):.0f} matched points in the middle one")
    print(f"{len(q)} of {len(cars)} cars ({len(q) / len(cars):.0%}) have at least 3 points; median error {np.median(error):.1%}, within 10%: {np.mean(error < 0.1):.0%}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
