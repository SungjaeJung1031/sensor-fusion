#pragma once
// An Extended Kalman Filter for the position and velocity of one car on the ground, from the range,
// angle and range rate of one radar that itself moves.
// Post: https://sungjaejung1031.github.io/blog/scientific-computing/kalman-filter-radar
#include <array>
#include <cmath>
#include <numbers>

using Vec4 = std::array<double, 4>;
using Mat4 = std::array<Vec4, 4>;

// Where the radar is on the ground, which way it looks, and how fast it moves.
struct RadarPose {
  double x = 0, y = 0;    // m
  double yaw = 0;         // rad, counterclockwise from the x axis
  double vx = 0, vy = 0;  // m/s
};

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

  void update_range(double measured, double sigma, const RadarPose& radar) {
    const Expected e = expected_range(state_, radar);
    correct(measured - e.value, e.slope, sigma);
  }
  void update_angle(double measured, double sigma, const RadarPose& radar) {
    const Expected e = expected_angle(state_, radar);
    correct(wrap_angle(measured - e.value), e.slope, sigma);
  }
  void update_rate(double measured, double sigma, const RadarPose& radar) {
    const Expected e = expected_rate(state_, radar);
    correct(measured - e.value, e.slope, sigma);
  }

  const Vec4& state() const { return state_; }
  const Mat4& covariance() const { return p_; }

 private:
  // One measured number corrects all four state variables.
  void correct(double innovation, const Vec4& slope, double sigma) {
    Vec4 ph{};  // P H^T: the covariance of each state variable with the expected measurement
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) ph[i] += p_[i][j] * slope[j];
    double s = sigma * sigma;
    for (int i = 0; i < 4; ++i) s += slope[i] * ph[i];

    for (int i = 0; i < 4; ++i) state_[i] += ph[i] / s * innovation;
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) p_[i][j] -= ph[i] * ph[j] / s;
  }

  Vec4 state_{};
  Mat4 p_{};
  double accel_sigma_;
};
