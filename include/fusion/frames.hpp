#pragma once
// Moves points between coordinate systems: sensor, car, ground. Post:
// https://sungjaejung1031.github.io/blog/scientific-computing/reading-nuscenes

struct Point {
  double x, y, z;
};

struct Quaternion {
  double w, x, y, z;  // the order of nuScenes; many libraries want w last
};

// Turns p by the rotation q (which has length 1).
inline Point rotate(const Quaternion& q, const Point& p) {
  // p + 2w (v x p) + 2 v x (v x p), where v is the vector part of q
  const Point a{2 * (q.y * p.z - q.z * p.y), 2 * (q.z * p.x - q.x * p.z), 2 * (q.x * p.y - q.y * p.x)};
  return {p.x + q.w * a.x + q.y * a.z - q.z * a.y, p.y + q.w * a.y + q.z * a.x - q.x * a.z,
          p.z + q.w * a.z + q.x * a.y - q.y * a.x};
}

// Where one coordinate system sits in another: a sensor on the car, or the car on the ground.
struct Placement {
  Point position;
  Quaternion direction;

  Point to_outer(const Point& p) const {
    const Point r = rotate(direction, p);
    return {r.x + position.x, r.y + position.y, r.z + position.z};
  }

  Point to_inner(const Point& p) const {
    const Quaternion back{direction.w, -direction.x, -direction.y, -direction.z};
    return rotate(back, {p.x - position.x, p.y - position.y, p.z - position.z});
  }
};
