#pragma once
// Three ways to find out how far away a car in a photo is, without a radar. Post:
// https://sungjaejung1031.github.io/blog/scientific-computing/better-camera-distances
#include <algorithm>
#include <cmath>

struct Distance {
  double meters = 0;  // to the center of the car; 0: unknown
  double sigma = 0;   // as a part of the distance
};

inline constexpr double kToCenter = 1.4;  // m from the visible end of a car to its center

// The wheels stand on the road. down is the angle from the horizon to the lower edge of the box.
inline Distance on_road(double down, double camera_height, double sigma = 0.3, double tilt_sigma = 0) {
  if (down < 0.006) return {};  // at the horizon or above
  const double meters = std::min(camera_height / std::tan(down) + kToCenter, 150.0);
  return {meters, std::min(std::hypot(sigma, tilt_sigma * meters / camera_height), 0.5)};
}

// Cars are about equally high. tall is the height of the box, in pixels divided by the focal length.
inline Distance from_height(double tall, int kind) {
  if (tall <= 0) return {};
  return kind == 2 ? Distance{1.55 / tall + 1.0, 0.2} : Distance{3.0 / tall + 1.0, 0.4};  // car; bus or truck
}

// Two estimates, each weighted by its certainty. The logarithm, because the errors are percentages.
inline Distance combine(const Distance& a, const Distance& b) {
  if (a.meters <= 0) return b;
  if (b.meters <= 0) return a;
  const double wa = 1 / (a.sigma * a.sigma), wb = 1 / (b.sigma * b.sigma);
  return {std::exp((wa * std::log(a.meters) + wb * std::log(b.meters)) / (wa + wb)), std::max(1 / std::sqrt(wa + wb), 0.08)};
}

// How much the road in front of one camera is tilted against the flat plane under the own car: a
// Kalman filter with a single number, taught by cars whose distance a radar knows.
class RoadTilt {
 public:
  void predict(double t) {
    if (started_) variance_ = std::min(variance_ + kWalk * kWalk * (t - t_), kUnknown);
    started_ = true;
    t_ = t;
  }

  void learn(double down, double camera_height, double radar_distance) {
    const double range = radar_distance - kToCenter;
    if (range < 5 || range > 60) return;
    const double measured = down - std::atan(camera_height / range);
    const double s = variance_ + kSigma * kSigma, innovation = measured - angle_;
    if (innovation * innovation > 9 * s) return;
    angle_ += variance_ / s * innovation;
    variance_ *= 1 - variance_ / s;
  }

  double angle() const { return angle_; }  // rad, positive if the road falls
  double sigma() const { return std::sqrt(variance_); }

 private:
  static constexpr double kUnknown = 0.0012;  // rad^2: a sigma of 2 degrees
  static constexpr double kWalk = 0.01;       // rad in one second
  static constexpr double kSigma = 0.012;     // rad: the lower edge of the box isn't exact
  double angle_ = 0, variance_ = kUnknown, t_ = 0;
  bool started_ = false;
};
