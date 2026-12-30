#pragma once
// A Kalman filter for the distance to one car and how fast that distance changes.
// Post: https://sungjaejung1031.github.io/blog/scientific-computing/kalman-filter-1d
#include <cmath>

class RangeFilter {
 public:
  // Starts from the first measured range. The rate is unknown, so it gets a large uncertainty.
  RangeFilter(double first_range, double range_sigma, double accel_sigma)
      : range_(first_range), p_rr_(range_sigma * range_sigma), accel_sigma_(accel_sigma) {}

  // Move the estimate dt seconds ahead, assuming the rate stays the same.
  void predict(double dt) {
    range_ += rate_ * dt;

    // P = F P F^T, with F = [1 dt; 0 1]
    p_rr_ += 2 * dt * p_rv_ + dt * dt * p_vv_;
    p_rv_ += dt * p_vv_;

    // P += Q: an unknown acceleration acts during dt.
    const double q = accel_sigma_ * accel_sigma_;
    p_rr_ += q * dt * dt * dt * dt / 4;
    p_rv_ += q * dt * dt * dt / 2;
    p_vv_ += q * dt * dt;
  }

  // Correct with a measured range.
  void update_range(double measured, double sigma) {
    const double innovation = measured - range_;
    const double s = p_rr_ + sigma * sigma;
    const double k_range = p_rr_ / s;
    const double k_rate = p_rv_ / s;

    range_ += k_range * innovation;
    rate_ += k_rate * innovation;

    p_vv_ -= k_rate * p_rv_;
    p_rv_ *= 1 - k_range;
    p_rr_ *= 1 - k_range;
  }

  // Correct with a measured rate (Doppler).
  void update_rate(double measured, double sigma) {
    const double innovation = measured - rate_;
    const double s = p_vv_ + sigma * sigma;
    const double k_range = p_rv_ / s;
    const double k_rate = p_vv_ / s;

    range_ += k_range * innovation;
    rate_ += k_rate * innovation;

    p_rr_ -= k_range * p_rv_;
    p_rv_ *= 1 - k_rate;
    p_vv_ *= 1 - k_rate;
  }

  double range() const { return range_; }
  double rate() const { return rate_; }
  double range_sigma() const { return std::sqrt(p_rr_); }
  double rate_sigma() const { return std::sqrt(p_vv_); }
  double covariance() const { return p_rv_; }

 private:
  double range_;          // m
  double rate_ = 0;       // m/s, positive when the car pulls away
  double p_rr_;           // variance of the range, m^2
  double p_rv_ = 0;       // covariance of range and rate, m^2/s
  double p_vv_ = 100;     // variance of the rate, (m/s)^2: a sigma of 10 m/s
  double accel_sigma_;    // how much the rate may change, m/s^2
};
