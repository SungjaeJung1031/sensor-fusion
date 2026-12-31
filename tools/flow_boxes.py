#!/usr/bin/env python3
"""Follow the boxes of find_cars from photo to photo with optical flow.

    python3 tools/flow_boxes.py FOLDERS out.csv images.csv found.csv [more pairs]     # needs OpenCV

FOLDERS is one folder or several, separated by commas, in which the photos are. For each box in each photo:
how fast it grows (1/s), measured with the points that could be followed from the photo before. If the network
finds nothing where the flow says a car should be, the old box is carried on, for at most three photos.

nuScenes' license also applies to the CSV file this script writes.
"""
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

MIN_SCORE, MAX_AGE, MAX_GAP = 0.3, 3, 0.3  # of the boxes; photos; s between photos
POINTS = dict(maxCorners=60, qualityLevel=0.02, minDistance=4, blockSize=5)
FLOW = dict(winSize=(17, 17), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02))


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def follow(old, new, box):
    """Where the box went, how much it grew, and how many points agree. None if too few do."""
    h, w = old.shape
    # The middle of the box: near its edges, there is often background.
    dx, dy = 0.1 * (box[2] - box[0]), 0.1 * (box[3] - box[1])
    l, t, r, b = max(int(box[0] + dx), 0), max(int(box[1] + dy), 0), min(int(box[2] - dx), w), min(int(box[3] - dy), h)
    if r - l < 8 or b - t < 8:
        return None
    p = cv2.goodFeaturesToTrack(old[t:b, l:r], **POINTS)
    if p is None or len(p) < 6:
        return None
    p = (p + np.array([l, t], np.float32)).astype(np.float32)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(old, new, p, None, **FLOW)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(new, old, q, None, **FLOW)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((back - p).reshape(-1, 2), axis=1) < 0.7)
    if good.sum() < 6:
        return None
    m, inliers = cv2.estimateAffinePartial2D(p[good], q[good], method=cv2.RANSAC, ransacReprojThreshold=1.0)
    if m is None or inliers.sum() < 6:
        return None
    scale = float(np.hypot(m[0, 0], m[0, 1]))
    cx, cy = m @ np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 1.0])
    hw, hh = scale * (box[2] - box[0]) / 2, scale * (box[3] - box[1]) / 2
    moved = [max(cx - hw, 0), max(cy - hh, 0), min(cx + hw, w), min(cy + hh, h)]
    return (moved, scale, int(inliers.sum())) if moved[2] - moved[0] > 5 and moved[3] - moved[1] > 5 and 0.7 < scale < 1.4 else None


def camera(job):
    folders, photos = job  # one camera of one drive: (time, file, boxes), sorted by time
    rows, active, old, before = [], [], None, None
    for t, name, boxes in photos:
        new = cv2.imread(str(next(f / name for f in folders if (f / name).exists())), cv2.IMREAD_GRAYSCALE)
        moved = []
        if old is not None and t - before < MAX_GAP:
            for box, score, kind, age in active:
                f = follow(old, new, box)
                if f:
                    moved.append((*f, score, kind, age))
        now, used = [], set()
        for box in boxes:
            best = max(range(len(moved)), key=lambda i: overlap(moved[i][0], box), default=None)
            fits = best is not None and best not in used and overlap(moved[best][0], box) > 0.4
            if fits:
                used.add(best)
            rate = np.log(moved[best][1]) / (t - before) if fits else np.nan
            rows.append([name, *(round(v, 1) for v in box[:4]), box[4], int(box[5]), f"{rate:.4f}", moved[best][2] if fits else 0, 0])
            now.append((box[:4], box[4], box[5], 0))
        for i, (box, scale, n, score, kind, age) in enumerate(moved):
            if i in used or age >= MAX_AGE or any(overlap(box, b) > 0.3 for b in boxes):
                continue
            rows.append([name, *(round(v, 1) for v in box), score, int(kind), f"{np.log(scale) / (t - before):.4f}", n, age + 1])
            now.append((box, score, kind, age + 1))
        active, old, before = now, new, t
    return rows


def main(folders, out, pairs, part):
    photos = {}
    for images, found in pairs:
        files = {r["image"]: r["file"] for r in csv.DictReader(open(images))}
        for name in files.values():
            photos.setdefault(name, [])
        for r in csv.DictReader(open(found)):
            if float(r["score"]) >= MIN_SCORE:
                photos[files[r["image"]]].append([float(r[k]) for k in ("left", "top", "right", "bottom", "score", "kind")])
    cameras = {}
    for name, boxes in photos.items():
        drive, channel, stamp = Path(name).stem.split("__")
        cameras.setdefault((drive, channel), []).append((int(stamp) / 1e6, name, sorted(boxes, key=lambda b: -b[4])))
    jobs = [([Path(f) for f in folders.split(",")], sorted(c, key=lambda p: p[0])) for _, c in sorted(cameras.items())]
    if part:
        k, n = map(int, part.split("/"))
        jobs = jobs[k::n]
    with Pool() as pool, open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "left", "top", "right", "bottom", "score", "kind", "growth", "points", "age"])
        for rows in pool.imap(camera, jobs, chunksize=1):
            w.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    part = sys.argv.pop() if "/" in sys.argv[-1] and len(sys.argv) % 2 == 0 else None
    main(sys.argv[1], sys.argv[2], list(zip(sys.argv[3::2], sys.argv[4::2])), part)
