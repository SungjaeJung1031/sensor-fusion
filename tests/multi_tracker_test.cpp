// Checks the pairing against trying everything, and the tracker on a small simulated scene.
#include "fusion/multi_tracker.hpp"

#include <cstdio>
#include <numeric>
#include <random>
#include <set>

#include "check.hpp"

using Costs = std::vector<std::vector<double>>;

double total(const Costs& cost, const std::vector<int>& column) {
  double sum = 0;
  for (std::size_t r = 0; r < column.size(); ++r) sum += column[r] < 0 ? kImpossible : cost[r][column[r]];
  return sum;
}

// The cheapest total over all possible pairings, nobody included.
double cheapest(const Costs& cost, std::size_t row, std::vector<char>& taken) {
  if (row == cost.size()) return 0;
  double best = kImpossible + cheapest(cost, row + 1, taken);
  for (std::size_t c = 0; c < taken.size(); ++c) {
    if (taken[c]) continue;
    taken[c] = 1;
    best = std::min(best, cost[row][c] + cheapest(cost, row + 1, taken));
    taken[c] = 0;
  }
  return best;
}

void pairing() {
  // Greedy takes the 1 and is left with the 10. Better: 2 + 2.
  const Costs trap{{1, 2}, {2, 10}};
  CHECK((assign(trap) == std::vector<int>{1, 0}));
  CHECK((assign_greedy(trap) == std::vector<int>{0, 1}));

  CHECK(assign({}).empty());
  CHECK((assign({{}, {}}) == std::vector<int>{-1, -1}));
  CHECK((assign({{kImpossible, 3}, {kImpossible, 4}}) == std::vector<int>{1, -1}));

  std::mt19937 rng(1);
  std::uniform_real_distribution<double> price(-5, 20);
  for (int round = 0; round < 3000; ++round) {
    const std::size_t rows = 1 + rng() % 5, columns = 1 + rng() % 5;
    Costs cost(rows, std::vector<double>(columns));
    for (auto& row : cost)
      for (double& c : row) c = rng() % 3 == 0 ? kImpossible : price(rng);
    const std::vector<int> mine = assign(cost);
    std::set<int> seen;
    for (const int c : mine) CHECK(c < 0 || seen.insert(c).second);  // no column twice
    std::vector<char> taken(columns, 0);
    CHECK(std::abs(total(cost, mine) - cheapest(cost, 0, taken)) < 1e-6);
    CHECK(total(cost, assign_greedy(cost)) >= total(cost, mine) - 1e-6);
  }
}

void grouping() {
  const TrackingSettings set;
  // Two returns of one car, one car beside it at another speed, one far away.
  const std::vector<Detection> returns{{20, 0, 5, true}, {21.5, 0.02, 5.3, true}, {20.5, 0.1, -9, true}, {50, 0, 5, true}};
  const std::vector<Detection> groups = group(returns, set);
  CHECK(groups.size() == 3);
  CHECK(groups[0].returns == 2 && groups[0].range == 20);
}

void standing_things_have_no_ground_speed() {
  const RadarPose radar{0, 0, 0.7, 8, 3};
  for (const double angle : {-1.0, 0.0, 0.5}) {
    const Vec4 post{20 * std::cos(0.7 + angle), 20 * std::sin(0.7 + angle), 0, 0};
    const Detection d{20, angle, expected_rate(post, radar).value, true};
    CHECK(std::abs(ground_speed(d, radar)) < 1e-12);
  }
}

// Two cars pass each other 4 m apart, and random false detections appear.
void two_cars_and_noise() {
  std::mt19937_64 rng(2);
  std::normal_distribution<double> unit;
  std::uniform_real_distribution<double> anywhere(0, 1);
  MultiTracker tracker;
  std::set<int> ids[2];
  int others = 0;
  for (int i = 0; i < 130; ++i) {
    const double t = 0.075 * i;
    const Vec4 cars[]{{-40 + 9 * t, 20, 9, 0}, {40 - 8 * t, 24, -8, 0}};
    std::vector<Detection> found;
    for (const Vec4& car : cars) {
      if (anywhere(rng) < 0.15) continue;  // not every scan sees every car
      const RadarPose radar{};
      found.push_back({expected_range(car, radar).value - 1.4 + 0.3 * unit(rng),
                       expected_angle(car, radar).value + 0.015 * unit(rng), expected_rate(car, radar).value + 0.2 * unit(rng), true});
    }
    if (anywhere(rng) < 0.3) found.push_back({10 + 60 * anywhere(rng), 3 * anywhere(rng), 20 * unit(rng), true});
    tracker.add_scan(t, {}, found);
    if (i < 15) continue;
    for (const Track& track : tracker.tracks()) {
      if (!tracker.reported(track)) continue;
      const Vec4& s = track.filter.state();
      const bool a = std::hypot(s[0] - cars[0][0], s[1] - cars[0][1]) < 2.5, b = std::hypot(s[0] - cars[1][0], s[1] - cars[1][1]) < 2.5;
      if (a) ids[0].insert(track.id);
      if (b) ids[1].insert(track.id);
      others += !a && !b;
    }
  }
  CHECK(ids[0].size() == 1 && ids[1].size() == 1);  // each car keeps its number
  CHECK(*ids[0].begin() != *ids[1].begin());
  CHECK(others == 0);  // no track on noise

  for (int i = 0; i < 20; ++i) tracker.add_scan(9.75 + 0.075 * i, {}, {});
  CHECK(tracker.tracks().empty());  // gone after a second without detections
}

// A car passes the own car, and the radars lose it for 0.9 s on the way. A camera sees it all the time.
// At the same time, a radar tracks a ghost that no camera sees.
struct Passing {
  std::set<int> ids;
  int ghosts = 0, reported_in_gap = 0;
};

Passing pass(const TrackingSettings& set, bool with_camera) {
  std::mt19937_64 rng(5);
  std::normal_distribution<double> unit;
  MultiTracker tracker(set);
  Passing result;
  for (int i = 0; i < 100; ++i) {
    const double t = 0.075 * i;
    const Vec4 car{40 - 12 * t, -8, -12, 0}, ghost{30, 25 - 5 * t, 0, -5};
    const auto measure = [&](const Vec4& c) {
      return Detection{expected_range(c, {}).value - 1.4 + 0.3 * unit(rng), expected_angle(c, {}).value + 0.01 * unit(rng),
                       expected_rate(c, {}).value + 0.2 * unit(rng), true};
    };
    const bool gap = t > 2.9 && t < 3.8;
    std::vector<Detection> found;
    if (!gap) found.push_back(measure(car));
    if (i < 35) found.push_back(measure(ghost));
    if (with_camera)
      tracker.add_photo(t, 0, 0, {{expected_angle(car, {}).value + 0.005 * unit(rng), 0.05, expected_range(car, {}).value * 1.2, false}});
    tracker.add_scan(t, {}, found);
    for (const Track& track : tracker.tracks()) {
      if (!tracker.reported(track)) continue;
      const Vec4& s = track.filter.state();
      if (std::hypot(s[0] - car[0], s[1] - car[1]) < 3) result.ids.insert(track.id), result.reported_in_gap += gap;
      if (std::hypot(s[0] - ghost[0], s[1] - ghost[1]) < 3) ++result.ghosts;
    }
  }
  return result;
}

void cameras() {
  TrackingSettings set;
  set.hold = 0.5;
  const Passing radar = pass(set, false);
  set.enough_alone = 40;
  set.carry = 1.0;
  const Passing both = pass(set, true);
  CHECK(radar.ghosts > 10 && both.ghosts == 0);              // no witness, no track
  CHECK(both.ids.size() == 1);                               // the car keeps its number
  CHECK(both.reported_in_gap > radar.reported_in_gap + 3);   // and is carried through the gap
}

// An ambiguous return continues a track only if a camera has just seen the car.
void ambiguous_returns_need_a_camera() {
  for (const bool seen : {false, true}) {
    TrackingSettings set;
    set.ambiguous_needs_camera = true;
    MultiTracker tracker(set);
    tracker.add_scan(0, {}, {{20, 0, 0, true}});
    if (seen) tracker.add_photo(0.05, 0, 0, {{0, 0.04, 21, false}});
    tracker.add_scan(0.075, {}, {{20, 0, 0, false}});
    CHECK(tracker.tracks().size() == 1 && tracker.tracks()[0].scans == (seen ? 2 : 1));
  }
}

int main() {
  cameras();
  ambiguous_returns_need_a_camera();
  pairing();
  grouping();
  standing_things_have_no_ground_speed();
  two_cars_and_noise();
  std::puts("multi_tracker: OK");
}
