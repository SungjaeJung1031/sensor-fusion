#!/usr/bin/env python3
"""Draw the lead car data from above: two SVG files, and the data for an animation.

    build/lead_car data/lead_car.csv data/trace.csv
    python3 tools/birds_eye_view.py /path/to/nuscenes data/trace.csv data/

scene.svg   one radar scan with the annotated boxes, the chosen return and the filter's range
on_car.svg  where on the car the chosen returns of all scans lie
scene.json  what scene.svg shows, for every scan (played by the blog post)
update.json the range-only filter before and after every update, and the car seen from the radar

The drawings are derived from nuScenes, so its license applies to them (see extract_lead_car.py).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from extract_lead_car import Drive

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#008a17"
INK, MUTED, GRID = "#222", "#555", "#e3e5e8"
CREDIT = "Data: nuScenes (Motional), CC BY-NC-SA 4.0. Drawing derived from it, same license."
SCENE_TIME = 1.0  # s
WHEELBASE = 2.59  # m, Renault Zoe
PATH_AHEAD = 3.0  # s


class Svg:
    def __init__(self, height, title):
        self.height, self.parts = height, []
        self.text(20, 24, title, 15, bold=True)

    def text(self, x, y, s, size=11, anchor="start", bold=False, color=INK):
        weight = "bold" if bold else "normal"
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
                          f'font-weight="{weight}" fill="{color}">{s}</text>')

    def path(self, points, stroke, width=1.5, fill="none", close=False, extra=""):
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points) + (" Z" if close else "")
        self.parts.append(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" {extra}/>')

    def dot(self, x, y, r, color, extra=""):
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" {extra}/>')

    def save(self, path):
        body = "\n".join(self.parts)
        path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {self.height}" '
                        f'font-family="Helvetica, Arial, sans-serif">\n'
                        f'<rect width="760" height="{self.height}" fill="#fff"/>\n{body}\n</svg>\n')


class OwnMotion:
    """Where the front radar is on the ground at each scan, and how the own car moves."""

    def __init__(self, drive):
        self.t = np.array([s["timestamp"] for s in drive.scans]) / 1e6
        origin = [drive.frames(s)[0](np.zeros(3)) for s in drive.scans]
        ahead = [drive.frames(s)[0](np.array([1.0, 0.0, 0.0])) - o for s, o in zip(drive.scans, origin)]
        self.p = np.array(origin)
        self.yaw = np.unwrap([np.arctan2(a[1], a[0]) for a in ahead])

    def motion(self, i):
        """Speed in m/s and turn rate in rad/s, over about 0.6 s around scan i."""
        a, b = max(0, i - 4), min(len(self.t) - 1, i + 4)
        dt = self.t[b] - self.t[a]
        return np.hypot(*(self.p[b] - self.p[a])[:2]) / dt, (self.yaw[b] - self.yaw[a]) / dt

    def wheel_angle(self, i):
        """The angle of the front wheels that gives this turn (bicycle model, no slip)."""
        speed, turn = self.motion(i)
        return np.arctan2(WHEELBASE * turn, speed)


def corners(center, ahead, length, width):
    side = np.array([-ahead[1], ahead[0], 0.0])
    return [center + ahead * a * length / 2 + side * b * width / 2
            for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def scene(drive, trace, path):
    scan = min(drive.scans, key=lambda s: abs(s["timestamp"] / 1e6 - drive.car.t[0] - SCENE_TIME))
    t = scan["timestamp"] / 1e6
    row = min(trace, key=lambda r: abs(float(r["t"]) - (t - drive.car.t[0])))
    returns = drive.returns(scan)
    chosen = drive.nearest_on_car(scan)[0]
    from_radar = drive.frames(scan)[1]

    own, i = OwnMotion(drive), drive.scans.index(scan)
    svg = Svg(442, f"One radar scan from above, {t - drive.car.t[0]:.1f} s into the drive")
    scale, x0, y0 = 20.5, 110, 259  # pixels per meter, and the radar's place in the drawing
    view = lambda p: (x0 + p[0] * scale, y0 - p[1] * scale)
    svg.parts.append('<defs><clipPath id="v"><rect x="20" y="44" width="720" height="310"/></clipPath></defs>')
    svg.parts.append('<g clip-path="url(#v)">')
    here = own.p[i]
    for gx in np.arange(np.floor(here[0] / 5) * 5 - 40, here[0] + 41, 5):
        for gy in np.arange(np.floor(here[1] / 5) * 5 - 40, here[1] + 41, 5):
            x, y = view(from_radar([gx, gy, here[2]]))
            if 20 < x < 740 and 44 < y < 354:
                svg.path([(x - 3, y), (x + 3, y)], "#b9bec6", 1)
                svg.path([(x, y - 3), (x, y + 3)], "#b9bec6", 1)
    for m in range(5, 31, 5):
        svg.path([view((m * np.cos(a), m * np.sin(a))) for a in np.linspace(-1.2, 1.5, 60)], GRID, 1)
    future = own.p[(own.t >= t) & (own.t <= t + PATH_AHEAD)]
    svg.path([view(from_radar(p)) for p in future], GREEN, 2, extra='stroke-dasharray="6 4"')
    for track in drive.tracks.values():
        if not track.t[0] <= t <= track.t[-1]:
            continue
        box = [view(from_radar(c)) for c in corners(*track.at(t), track.length, track.width)]
        lead = track is drive.car
        svg.path(box, INK if lead else "#aaa", 2 if lead else 1.2, "#f3f4f6" if lead else "none", True)
    for p in returns:
        svg.dot(*view((p["x"], p["y"])), 3, "#8a8f98")
    bearing = np.arctan2(chosen["y"], chosen["x"])
    r = float(row["range_f"])
    arc = [view((r * np.cos(a), r * np.sin(a))) for a in np.linspace(bearing - 0.17, bearing + 0.17, 30)]
    svg.path(arc, BLUE, 2)
    svg.dot(*view((chosen["x"], chosen["y"])), 4.5, ORANGE, 'stroke="#fff" stroke-width="1.5"')
    svg.parts.append("</g>")

    svg.path([(x0 - 4.1 * scale, y0 - 18), (x0, y0 - 18), (x0, y0 + 18), (x0 - 4.1 * scale, y0 + 18)],
             INK, 1.5, "#fff", True)
    wheel = own.wheel_angle(i)
    for side in (-14, 14):
        cx, cy = x0 - 0.82 * scale, y0 + side
        dx, dy = 7 * np.cos(wheel), -7 * np.sin(wheel)
        svg.path([(cx - dx, cy - dy), (cx + dx, cy + dy)], INK, 5, extra='stroke-linecap="butt"')
    svg.text(x0 - 2.5 * scale, y0 + 4, "own car", 10, "middle")
    for m in range(0, 31, 5):
        svg.text(x0 + m * scale, 370, f"{m} m", 10, "middle", color=MUTED)
    lead_x, lead_y = view(from_radar(drive.car.at(t)[0]))
    svg.text(lead_x + 10, lead_y + 40, "car ahead", 11, "middle", True)
    y = 392
    for x, color, label in ((20, "#8a8f98", "radar returns"), (130, ORANGE, "return used"),):
        svg.dot(x + 6, y - 4, 4, color)
        svg.text(x + 18, y, label)
    svg.path([(236, y - 4), (254, y - 4)], BLUE, 2)
    svg.text(260, y, f"filter: {r:.1f} m, direction not estimated")
    svg.path([(476, y - 9), (494, y - 9), (494, y + 1), (476, y + 1)], "#aaa", 1.2, close=True)
    svg.text(500, y, "annotated boxes (cars, people, objects)")
    svg.path([(20, y + 14), (38, y + 14)], GREEN, 2, extra='stroke-dasharray="6 4"')
    svg.text(44, y + 18, "path of the own car, next 3 s")
    svg.path([(243, y + 14), (249, y + 14)], "#9aa0a8", 1)
    svg.path([(246, y + 11), (246, y + 17)], "#9aa0a8", 1)
    svg.text(260, y + 18, "fixed points on the ground, 5 m apart")
    svg.text(20, 432, CREDIT, 9, color=MUTED)
    svg.save(path)


def on_car(drive, path):
    places = np.array([found[1:] for s in drive.scans if (found := drive.nearest_on_car(s))])
    length, width = drive.car.length, drive.car.width
    from_rear = places[:, 0] + length / 2

    svg = Svg(388, f"Where on the car the {len(places)} returns come from")
    scale, x0, y0 = 118, 130, 198  # x0 is the rear face of the box
    x = lambda m: x0 + m * scale
    svg.path([(x(0), y0 - width / 2 * scale), (x(length), y0 - width / 2 * scale),
              (x(length), y0 + width / 2 * scale), (x(0), y0 + width / 2 * scale)], INK, 2, "#f6f7f9", True)
    for a, b in zip(from_rear, places[:, 1]):
        svg.dot(x(a), y0 - b * scale, 4, ORANGE, 'fill-opacity="0.35"')
    mean = from_rear.mean()
    svg.path([(x(mean), 52), (x(mean), 344)], MUTED, 1.5, extra='stroke-dasharray="6 4"')
    svg.text(x(mean) + 8, 60, f"mean: {mean:.2f} m inside the box", 12, bold=True)
    svg.text(x(0) - 10, y0 - 30, "rear face", 11, "end", True)
    svg.text(x(0) - 10, y0 - 15, "of the box", 11, "end")
    svg.path([(24, y0 + 20), (x(0) - 12, y0 + 20)], MUTED, 1.5)
    svg.path([(x(0) - 20, y0 + 15), (x(0) - 12, y0 + 20), (x(0) - 20, y0 + 25)], MUTED, 1.5)
    svg.text(24, y0 + 38, "from the radar", 11, color=MUTED)
    svg.text(x(length) - 12, y0 + 4, "front of the car", 11, "end", color=MUTED)
    for m in range(0, 5):
        svg.text(x(m), 358, f"{m} m", 10, "middle", color=MUTED)
    svg.text(20, 380, CREDIT, 9, color=MUTED)
    svg.save(path)


def animation(drive, trace, path):
    """Positions in meters, x ahead of the radar and y to its left, rounded to 5 cm."""
    grid = lambda v: round(round(float(v) * 20) / 20, 2)
    in_view = lambda x, y: -1 < x < 31 and -5 < y < 11
    frames = []
    own = OwnMotion(drive)
    start = own.p[0]
    for i, scan in enumerate(drive.scans):
        found = drive.nearest_on_car(scan)
        if found is None:
            continue
        t = scan["timestamp"] / 1e6
        since = t - drive.car.t[0]
        row = min(trace, key=lambda r: abs(float(r["t"]) - since))
        from_radar = drive.frames(scan)[1]
        boxes = []
        for track in drive.tracks.values():
            if track is not drive.car and track.t[0] <= t <= track.t[-1]:
                c = [from_radar(p) for p in corners(*track.at(t), track.length, track.width)]
                if any(in_view(p[0], p[1]) for p in c):
                    boxes.append([grid(v) for p in c for v in p[:2]])
        lead = [from_radar(p) for p in corners(*drive.car.at(t), drive.car.length, drive.car.width)]
        others = [(p["x"], p["y"]) for p in drive.returns(scan) if in_view(p["x"], p["y"])]
        speed, turn = own.motion(i)
        frames.append({"t": round(since, 3),
                       # The radar's place on the ground (m) and heading (rad), relative to the start.
                       "own": [round(float(v), 3) for v in (*(own.p[i] - start)[:2], own.yaw[i])],
                       "speed": round(float(speed), 1), "turn": round(float(np.degrees(turn)), 1),
                       "wheel": round(float(own.wheel_angle(i)), 3),
                       "lead": [grid(v) for p in lead for v in p[:2]],
                       "boxes": boxes, "returns": [grid(v) for p in others for v in p],
                       "used": [grid(found[0]["x"]), grid(found[0]["y"])],
                       "range": round(float(row["range"]), 1), "rate": round(float(row["rate"]), 2),
                       "filter": round(float(row["range_f"]), 2)})
    path.write_text(json.dumps({"credit": CREDIT, "frames": frames}, separators=(",", ":")))


def updates(drive, trace, path):
    """Car positions along (x) and across (y) the line from the radar to the car's rear face."""
    number = lambda v, digits=3: round(float(v), digits)
    steps = []
    for scan in drive.scans:
        found = drive.nearest_on_car(scan)
        if found is None:
            continue
        t = scan["timestamp"] / 1e6
        row = min(trace, key=lambda r: abs(float(r["t"]) - (t - drive.car.t[0])))
        from_radar = drive.frames(scan)[1]
        center, ahead = drive.car.at(t)
        rear = from_radar(center - ahead * drive.car.length / 2)
        sight = np.arctan2(rear[1], rear[0])
        c, s = np.cos(sight), np.sin(sight)
        turn = lambda p: (p[0] * c + p[1] * s, p[1] * c - p[0] * s)
        box = [turn(from_radar(p)) for p in corners(center, ahead, drive.car.length, drive.car.width)]
        used = found[0]
        steps.append({"t": number(row["t"]), "z": number(row["range"]),
                      "side": number(turn((used["x"], used["y"]))[1], 2),
                      "box": [number(v, 2) for p in box for v in p],
                      # range, its sigma, rate, its sigma
                      "prior": [number(row[k]) for k in ("prior_range", "prior_range_s", "prior_rate", "prior_rate_s")],
                      "post": [number(row[k]) for k in ("ro_range", "ro_range_s", "ro_rate", "ro_rate_s")]})
    path.write_text(json.dumps({"credit": CREDIT, "sigma": 0.25, "steps": steps}, separators=(",", ":")))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    drive = Drive(Path(sys.argv[1]))
    with open(sys.argv[2]) as f:
        trace = list(csv.DictReader(f))
    out = Path(sys.argv[3])
    scene(drive, trace, out / "scene.svg")
    on_car(drive, out / "on_car.svg")
    animation(drive, trace, out / "scene.json")
    updates(drive, trace, out / "update.json")
