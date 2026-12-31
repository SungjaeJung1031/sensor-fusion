// Checks the distances from a photo with made-up cars on flat and tilted roads.
#include "fusion/car_distance.hpp"

#include <cstdio>
#include <random>

#include "check.hpp"
#include "fusion/multi_tracker.hpp"

bool near(double a, double b, double tolerance) { return std::abs(a - b) <= tolerance; }

int main() {
  constexpr double kHeight = 1.5;  // m, of the camera
  CHECK(near(on_road(std::atan(kHeight / 30), kHeight).meters, 31.4, 1e-9));
  CHECK(on_road(-0.01, kHeight).meters == 0);  // above the horizon: no answer
  CHECK(near(from_height(1.55 / 30, 2).meters, 31, 1e-9));

  const Distance sure{20, 0.1}, vague{40, 0.4};
  CHECK(combine(sure, {}).meters == 20 && combine({}, vague).meters == 40);
  const Distance both = combine(sure, vague);
  CHECK(both.meters > 20 && both.meters < 23 && both.sigma < 0.1);

  // Cars that a radar measures teach the tilt; another car on the same road is then in the right place.
  std::mt19937_64 rng(4);
  std::normal_distribution<double> unit;
  std::uniform_real_distribution<double> range(15, 50);
  RoadTilt tilt;
  const double true_tilt = 0.035;  // 2 degrees
  for (int i = 0; i < 60; ++i) {
    const double r = range(rng);
    tilt.predict(i / 12.0);
    tilt.learn(std::atan(kHeight / r) + true_tilt + 0.004 * unit(rng), kHeight, r + kToCenter);
  }
  CHECK(near(tilt.angle(), true_tilt, 0.006) && tilt.sigma() < 0.006);
  const double seen = std::atan(kHeight / 25) + true_tilt;
  CHECK(on_road(seen, kHeight).meters < 18);  // on a flat road, it would be much too near
  CHECK(near(on_road(seen - tilt.angle(), kHeight).meters, 26.4, 3));

  // The growth alone doesn't give a distance, but it corrects the speed of a car at a known distance.
  CarTracker car(30, 0, {}, 1);
  for (int i = 0; i < 40; ++i) car.update_growth(10.0 / 30 + 0.1 * unit(rng), 0.1, {});
  CHECK(near(car.state()[2], -10, 1.5));

  // Cameras that miss the cars a radar is sure of aren't asked for a witness anymore.
  TrackingSettings set;
  set.enough_alone = 1000;
  set.blind_below = 0.75;
  MultiTracker tracker(set);
  for (int i = 0; i < 25; ++i) tracker.add_scan(0.075 * i, {}, {{40 - 0.6 * i, 0, -8, true}});
  CHECK(tracker.eyesight() > 0.75 && !tracker.reported(tracker.tracks().at(0)));
  for (int i = 25; i < 50; ++i) tracker.add_scan(0.075 * i, {}, {{40 - 0.6 * i, 0, -8, true}});
  CHECK(tracker.eyesight() < 0.75 && tracker.reported(tracker.tracks().at(0)));
  std::puts("car_distance: OK");
}
