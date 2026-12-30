// Checks CarTracker against numerical slopes, the one-dimensional filter and simulated drives.
#include "fusion/car_tracker.hpp"

#include <cmath>
#include <cstdio>
#include <random>

#include "check.hpp"
#include "fusion/range_filter.hpp"

bool near(double a, double b, double tolerance) { return std::abs(a - b) <= tolerance; }

constexpr double kDt = 0.075, kRange = 0.25, kAngle = 0.0175, kRate = 0.15, kAccel = 1.0;

// The slopes written by hand must match what happens when each state variable changes a little.
void slopes() {
  const Vec4 s{14, 9, -3, 7};
  const RadarPose radar{2, -1, 0.4, 5, -2};
  for (auto expected : {expected_range, expected_angle, expected_rate}) {
    const Expected e = expected(s, radar);
    for (int i = 0; i < 4; ++i) {
      Vec4 up = s, down = s;
      up[i] += 1e-5;
      down[i] -= 1e-5;
      const double slope = (expected(up, radar).value - expected(down, radar).value) / 2e-5;
      CHECK(near(e.slope[i], slope, 1e-8));
    }
  }
}

void angles_wrap() {
  constexpr double pi = std::numbers::pi;
  CHECK(near(wrap_angle(pi + 0.1), -pi + 0.1, 1e-12));
  // The car is straight behind: 179 and -179 degrees are 2 degrees apart, not 358.
  CarTracker f(20, pi - 0.0175, {}, kAccel);
  f.update_angle(-pi + 0.0175, kAngle, {});
  CHECK(near(f.state()[0], -20, 0.1));
  CHECK(std::abs(f.state()[1]) < 0.5);
}

// A radar standing still and a car straight ahead: nothing is left but range and rate.
void straight_ahead_is_part_one() {
  RangeFilter one(20, 1.0, kAccel);
  CarTracker two(20, 0, {}, kAccel);
  // Bring both to the same start: RangeFilter begins with a rate sigma of 10, CarTracker with 15.
  one.update_rate(0.5, 0.01);
  two.update_rate(0.5, 0.01, {});
  for (int i = 0; i < 100; ++i) {
    one.predict(kDt);
    two.predict(kDt);
    const double z = 20 + 0.04 * i + 0.1 * std::sin(i);
    one.update_range(z, kRange);
    two.update_range(z, kRange, {});
    CHECK(near(one.range(), two.state()[0], 1e-3));
    CHECK(near(one.rate(), two.state()[2], 1e-3));
    CHECK(near(two.state()[1], 0, 1e-12));
  }
}

// Own car in a turn, other car ahead. The claimed sigmas must match the actual errors.
void sigmas_are_honest() {
  std::mt19937_64 rng(1);
  std::normal_distribution<double> unit;
  constexpr int kDrives = 4000;
  int inside[4]{};
  for (int d = 0; d < kDrives; ++d) {
    Vec4 car{12, 7, 5 + unit(rng), 5 + unit(rng)};
    RadarPose radar{0, 0, 0, 6, 0};
    auto measure = [&](Expected (*expected)(const Vec4&, const RadarPose&), double sigma) {
      return expected(car, radar).value + sigma * unit(rng);
    };
    const double first_range = measure(expected_range, kRange);
    CarTracker f(first_range, measure(expected_angle, kAngle), radar, kAccel);
    for (int i = 0; i < 100; ++i) {
      for (int k = 0; k < 2; ++k) {
        const double a = kAccel * unit(rng);
        car[k] += car[k + 2] * kDt + a * kDt * kDt / 2;
        car[k + 2] += a * kDt;
      }
      radar.x += radar.vx * kDt;
      radar.y += radar.vy * kDt;
      radar.yaw += 0.15 * kDt;
      radar.vx = 6 * std::cos(radar.yaw);
      radar.vy = 6 * std::sin(radar.yaw);

      f.predict(kDt);
      f.update_range(measure(expected_range, kRange), kRange, radar);
      f.update_angle(measure(expected_angle, kAngle), kAngle, radar);
      f.update_rate(measure(expected_rate, kRate), kRate, radar);
    }
    for (int k = 0; k < 4; ++k)
      inside[k] += std::abs(f.state()[k] - car[k]) < std::sqrt(f.covariance()[k][k]);
  }
  const char* names[] = {"x", "y", "vx", "vy"};
  for (int k = 0; k < 4; ++k) {
    const double percent = 100.0 * inside[k] / kDrives;
    std::printf("%s within 1 sigma: %.1f%% (expected 68.3%%)\n", names[k], percent);
    CHECK(near(percent, 68.3, 2.5));
  }
}

int main() {
  slopes();
  angles_wrap();
  straight_ahead_is_part_one();
  sigmas_are_honest();
  std::puts("car_tracker: OK");
}
