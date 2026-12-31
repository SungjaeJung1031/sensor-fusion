#pragma once
// An Extended Kalman Filter for the position and velocity of one car on the ground, from the range,
// angle and range rate of one radar that itself moves.
// Post: https://sungjaejung1031.github.io/blog/scientific-computing/kalman-filter-radar
#include <array>
#include <cmath>
#include <limits>
#include <numbers>

using Vec4 = std::array<double, 4>;
using Mat4 = std::array<Vec4, 4>;

// Where the radar is on the ground, which way it looks, and how fast it moves.
struct RadarPose {
  double x = 0, y = 0;    // m
  double yaw = 0;         // rad, counterclockwise from the x axis
  double vx = 0, vy = 0;  // m/s
};

// The own car on the ground: its reference point, direction, velocity and turn rate.
struct OwnPose {
  double x = 0, y = 0;    // m
  double yaw = 0;         // rad
  double vx = 0, vy = 0;  // m/s
  double turn = 0;        // rad/s
};

// Where a radar is bolted to the car, seen from the car's reference point.
struct Mount {
  double x = 0, y = 0;  // m, ahead and to the left
  double yaw = 0;       // rad
};

// Where a mounted radar is on the ground, and how fast it moves. In a turn, that depends on its place.
inline RadarPose radar_pose(const OwnPose& own, const Mount& mount) {
  const double c = std::cos(own.yaw), s = std::sin(own.yaw);
  const double x = mount.x * c - mount.y * s, y = mount.x * s + mount.y * c;
  return {own.x + x, own.y + y, own.yaw + mount.yaw, own.vx - own.turn * y, own.vy + own.turn * x};
}

// The angle that means the same direction, between -pi and pi.
inline double wrap_angle(double a) { return std::remainder(a, 2 * std::numbers::pi); }

// A measurement the state predicts, and how it changes with each state variable.
struct Expected {
  double value;
  Vec4 slope;
};

// The state is x, y, vx, vy.
inline Expected expected_range(const Vec4& s, const RadarPose& radar) {
  const double dx = s[0] - radar.x, dy = s[1] - radar.y;
  const double r = std::hypot(dx, dy);
  return {r, {dx / r, dy / r, 0, 0}};
}

inline Expected expected_angle(const Vec4& s, const RadarPose& radar) {
  const double dx = s[0] - radar.x, dy = s[1] - radar.y;
  const double r2 = dx * dx + dy * dy;
  return {wrap_angle(std::atan2(dy, dx) - radar.yaw), {-dy / r2, dx / r2, 0, 0}};
}

inline Expected expected_rate(const Vec4& s, const RadarPose& radar) {
  const double dx = s[0] - radar.x, dy = s[1] - radar.y;
  const double r = std::hypot(dx, dy);
  const double ux = dx / r, uy = dy / r;                          // direction to the car
  const double wx = s[2] - radar.vx, wy = s[3] - radar.vy;        // velocity relative to the radar
  const double rate = wx * ux + wy * uy;                          // the part along the direction
  return {rate, {(wx - rate * ux) / r, (wy - rate * uy) / r, ux, uy}};
}

// How fast the picture of the car grows, in 1/s: minus the rate divided by the range.
inline Expected expected_growth(const Vec4& s, const RadarPose& camera) {
  const Expected range = expected_range(s, camera), rate = expected_rate(s, camera);
  Expected growth{-rate.value / range.value, {}};
  for (int i = 0; i < 4; ++i)
    growth.slope[i] = -(rate.slope[i] * range.value - rate.value * range.slope[i]) / (range.value * range.value);
  return growth;
}

// How well measurements fit: the squared innovations in sigmas, added up, and the logarithm of the
// variances that were expected. Small means a good fit.
struct Fit {
  double surprise = 0;
  double log_volume = 0;
  int measurements = 0;
};

constexpr double kNoGate = std::numeric_limits<double>::infinity();

class CarTracker {
 public:
  // Starts from the first measured range and angle. The velocity is unknown.
  CarTracker(double range, double angle, const RadarPose& radar, double accel_sigma)
      : accel_sigma_(accel_sigma) {
    const double direction = radar.yaw + angle;
    state_ = {radar.x + range * std::cos(direction), radar.y + range * std::sin(direction), 0, 0};
    p_[0][0] = p_[1][1] = 1.0;       // m^2
    p_[2][2] = p_[3][3] = 15 * 15;   // (m/s)^2
  }

  void predict(double dt) {
    // P = F P F^T + Q for x and vx, y and vy: the RangeFilter of part 1, twice.
    for (int i = 0; i < 2; ++i) state_[i] += state_[i + 2] * dt;
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 4; ++j) p_[i][j] += dt * p_[i + 2][j];  // F P
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 2; ++j) p_[i][j] += dt * p_[i][j + 2];  // (F P) F^T
    const double q = accel_sigma_ * accel_sigma_;
    for (int i = 0; i < 2; ++i) {
      p_[i][i] += q * dt * dt * dt * dt / 4;
      p_[i][i + 2] += q * dt * dt * dt / 2;
      p_[i + 2][i] += q * dt * dt * dt / 2;
      p_[i + 2][i + 2] += q * dt * dt;
    }
  }

  // Each update returns false and changes nothing if the innovation is more than `gate` sigmas.
  bool update_range(double measured, double sigma, const RadarPose& radar, double gate = kNoGate) {
    const Expected e = expected_range(state_, radar);
    return correct(measured - e.value, e.slope, sigma, gate);
  }
  bool update_angle(double measured, double sigma, const RadarPose& radar, double gate = kNoGate) {
    const Expected e = expected_angle(state_, radar);
    return correct(wrap_angle(measured - e.value), e.slope, sigma, gate);
  }
  bool update_rate(double measured, double sigma, const RadarPose& radar, double gate = kNoGate) {
    const Expected e = expected_rate(state_, radar);
    return correct(measured - e.value, e.slope, sigma, gate);
  }

  bool update_growth(double measured, double sigma, const RadarPose& camera, double gate = kNoGate) {
    const Expected e = expected_growth(state_, camera);
    return correct(measured - e.value, e.slope, sigma, gate);
  }

  // Makes the position uncertain along one direction: the distance is known only roughly.
  void blur_along(double direction, double sigma) {
    const double u[] = {std::cos(direction), std::sin(direction)};
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j) p_[i][j] += sigma * sigma * u[i] * u[j];
  }

  // The uncertainty of the speed, along the direction of motion.
  double speed_sigma() const {
    const double v2 = state_[2] * state_[2] + state_[3] * state_[3];
    if (v2 == 0) return std::sqrt(p_[2][2]);
    double sum = 0;
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j) sum += state_[2 + i] * p_[2 + i][2 + j] * state_[2 + j];
    return std::sqrt(sum / v2);
  }

  // The fit of all updates since the last call.
  Fit take_fit() {
    const Fit f = fit_;
    fit_ = {};
    return f;
  }

  const Vec4& state() const { return state_; }
  const Mat4& covariance() const { return p_; }

 private:
  // One measured number corrects all four state variables.
  bool correct(double innovation, const Vec4& slope, double sigma, double gate) {
    Vec4 ph{};  // P H^T: the covariance of each state variable with the expected measurement
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) ph[i] += p_[i][j] * slope[j];
    double s = sigma * sigma;
    for (int i = 0; i < 4; ++i) s += slope[i] * ph[i];
    if (std::abs(innovation) > gate * std::sqrt(s)) return false;
    fit_.surprise += innovation * innovation / s;
    fit_.log_volume += std::log(s);
    ++fit_.measurements;

    for (int i = 0; i < 4; ++i) state_[i] += ph[i] / s * innovation;
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) p_[i][j] -= ph[i] * ph[j] / s;
    return true;
  }

  Vec4 state_{};
  Mat4 p_{};
  double accel_sigma_;
  Fit fit_;
};
