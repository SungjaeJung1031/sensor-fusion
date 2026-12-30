// Checks RangeFilter against hand calculations and simulated drives whose truth is known exactly.
#include "fusion/range_filter.hpp"

#include <cmath>
#include <cstdio>
#include <random>

#include "check.hpp"

bool near(double a, double b, double tolerance) { return std::abs(a - b) <= tolerance; }

// The numbers worked out in the post: start at 10 m +- 1 m, rate unknown (sigma 10 m/s).
void hand_calculation() {
  RangeFilter f(10.0, 1.0, 0.0);
  f.predict(1.0);
  CHECK(near(f.range(), 10.0, 1e-12));
  CHECK(near(f.range_sigma(), std::sqrt(101.0), 1e-12));  // 1 + 1^2 * 100
  CHECK(near(f.covariance(), 100.0, 1e-12));

  f.update_range(12.0, 1.0);
  CHECK(near(f.range(), 10 + 2 * 101.0 / 102.0, 1e-12));
  CHECK(near(f.rate(), 2 * 100.0 / 102.0, 1e-12));  // learned the rate without measuring it
}

void update_never_adds_uncertainty() {
  RangeFilter f(20.0, 0.25, 1.0);
  for (int i = 0; i < 200; ++i) {
    f.predict(0.075);
    const double r = f.range_sigma(), v = f.rate_sigma();
    f.update_range(20.0, 0.25);
    f.update_rate(0.0, 0.15);
    CHECK(f.range_sigma() < r && f.rate_sigma() < v);
    const double c = f.covariance();
    CHECK(c * c <= std::pow(f.range_sigma() * f.rate_sigma(), 2));  // P stays a valid covariance
  }
}

void uncertainty_grows_without_measurements() {
  RangeFilter f(20.0, 0.25, 1.0);
  for (int i = 0; i < 50; ++i) {
    f.predict(0.075);
    f.update_range(20.0, 0.25);
  }
  double last = f.range_sigma();
  for (int i = 0; i < 27; ++i) {
    f.predict(0.075);
    CHECK(f.range_sigma() > last);
    last = f.range_sigma();
  }
}

// Drives that match the model exactly: the claimed sigma must then match the actual errors.
void sigmas_are_honest() {
  std::mt19937_64 rng(1);
  std::normal_distribution<double> unit;
  constexpr double kDt = 0.075, kRange = 0.25, kRate = 0.15, kAccel = 1.0;
  int inside_range = 0, inside_rate = 0;
  constexpr int kDrives = 4000;
  for (int d = 0; d < kDrives; ++d) {
    double range = 20, rate = 2 * unit(rng);
    RangeFilter f(range + kRange * unit(rng), kRange, kAccel);
    for (int i = 0; i < 100; ++i) {
      const double a = kAccel * unit(rng);
      range += rate * kDt + a * kDt * kDt / 2;
      rate += a * kDt;
      f.predict(kDt);
      f.update_range(range + kRange * unit(rng), kRange);
      f.update_rate(rate + kRate * unit(rng), kRate);
    }
    inside_range += std::abs(f.range() - range) < f.range_sigma();
    inside_rate += std::abs(f.rate() - rate) < f.rate_sigma();
  }
  const double r = 100.0 * inside_range / kDrives, v = 100.0 * inside_rate / kDrives;
  std::printf("truth within 1 sigma: range %.1f%%, rate %.1f%% (expected 68.3%%)\n", r, v);
  CHECK(near(r, 68.3, 2.5));
  CHECK(near(v, 68.3, 2.5));
}

// A constant offset goes straight through, and the reported sigma doesn't show it.
void bias_is_not_filtered() {
  RangeFilter f(20.9, 0.25, 1.0);
  for (int i = 0; i < 500; ++i) {
    f.predict(0.075);
    f.update_range(20.9, 0.25);  // the truth is 20.0
  }
  CHECK(near(f.range(), 20.9, 1e-6));
  CHECK(f.range_sigma() < 0.15);
}

int main() {
  hand_calculation();
  update_never_adds_uncertainty();
  uncertainty_grows_without_measurements();
  sigmas_are_honest();
  bias_is_not_filtered();
  std::puts("range_filter: OK");
}
