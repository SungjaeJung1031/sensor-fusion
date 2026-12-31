#!/usr/bin/env python3
"""Prepare the photos of the post about finding cars: smaller copies, annotated boxes and all found boxes.

    python3 tools/photo_boxes_view.py list data > data/some.csv          # the photos to look at
    build/find_cars yolox_s.onnx /path/to/nuscenes data/some.csv data/some_found.csv --keep-doubles
    python3 tools/photo_boxes_view.py /path/to/nuscenes data data/photos   # needs Pillow

nuScenes' license also applies to the files (see extract_lead_car.py).
"""
import csv
import json
import sys
from pathlib import Path

# scene, number of the photo of the front camera, title
SHOWN = [("scene-0103", 28, "parked cars on both sides"), ("scene-0061", 28, "a van and a road sign"),
         ("scene-0655", 28, "a bus and work vehicles"), ("scene-0916", 28, "a parking lot"),
         ("scene-0796", 8, "a crossing"), ("scene-1077", 8, "oncoming cars at night"),
         ("scene-1077", 28, "the same drive, ten seconds later"), ("scene-1100", 8, "a crossing at night")]
SCORE = 0.39


def chosen(data):
    rows = [r for r in csv.DictReader((data / "images.csv").open()) if r["camera"] == "CAM_FRONT"]
    for scene, number, title in SHOWN:
        yield [r for r in rows if r["scene"] == scene][number], title


def main(root, data, out):
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    read = lambda name: list(csv.DictReader((data / name).open()))
    boxes, found, photos = read("image_boxes.csv"), read("some_found.csv"), []
    side = ("left", "top", "right", "bottom")
    for row, title in chosen(data):
        name = f"{row['scene']}-{row['image']}.jpg"
        Image.open(root / row["file"]).resize((800, 450), Image.LANCZOS).save(out / name, quality=80)
        mine = lambda rows: [r for r in rows if r["image"] == row["image"]]
        photos.append({"file": name, "title": title,
                       "cars": [[round(float(b[s])) for s in side] + [int(b["counts"])] for b in mine(boxes)],
                       "found": sorted(([round(float(f[s])) for s in side] + [round(float(f["score"]), 3)] for f in mine(found)),
                                       key=lambda f: -f[4])})
    (out / "photos.json").write_text(json.dumps(
        {"credit": "Photos and annotations: nuScenes, \u00a9 Motional, CC BY-NC-SA 4.0", "score": SCORE, "photos": photos},
        separators=(",", ":"), ensure_ascii=False))
    print(f"{len(photos)} photos, {sum(f.stat().st_size for f in out.iterdir()) / 1e3:.0f} kB -> {out}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "list":
        print("image,scene,camera,sample_time_us,file")
        for row, _ in chosen(Path(sys.argv[2])):
            print(",".join(row.values()))
    elif len(sys.argv) == 4:
        main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        sys.exit(__doc__)
