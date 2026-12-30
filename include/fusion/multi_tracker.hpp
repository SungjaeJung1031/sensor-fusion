#pragma once
// Follows many cars at once: groups radar returns, decides which group belongs to which track, and
// starts and ends tracks. Post:
// https://sungjaejung1031.github.io/blog/scientific-computing/kalman-filter-many-cars
#include <algorithm>
#include <cmath>
#include <vector>

#include "fusion/assignment.hpp"
#include "fusion/car_tracker.hpp"

// One radar return, or one group of them.
struct Detection {
  double range, angle, rate;
  bool clear;      // the rate is unambiguous
  int returns = 1;
};

// How fast the reflecting thing itself moves along the line of sight: the measured rate without the
// part that comes from the radar's own motion. Zero for everything that stands still.
inline double ground_speed(const Detection& d, const RadarPose& radar) {
  const double direction = radar.yaw + d.angle;
  return d.rate + radar.vx * std::cos(direction) + radar.vy * std::sin(direction);
}

struct TrackingSettings {
  double min_ground_speed = 1.0;  // m/s along the line of sight: slower returns are standing things
  bool use_ambiguous = false;   // returns without a usable rate may continue a track, not start one
  double group_distance = 3.5;  // m between neighboring returns of one car
  double group_rate = 2.0;      // m/s
  double accel_sigma = 3.0;     // m/s^2
  double range_sigma = 0.6;     // m
  double angle_sigma = 0.0175;  // rad
  double spot_sigma = 0.5;      // m sideways
  double rate_sigma = 0.3;      // m/s
  double to_center = 1.4;       // m from the reflecting spot to the center of the car
  double max_surprise = 9.2;    // of range and angle; 1% of the right pairs are above
  double max_surprise_rate = 11.3;  // of range, angle and rate
  int confirm_after = 6;        // detections
  double drop_new_after = 0.3;  // s without a detection, not yet confirmed
  double drop_after = 1.0;      // s without a detection, confirmed
  double merge_distance = 3.0;  // m: two tracks this close and equally fast are one car
  double merge_speed = 2.0;     // m/s
  double min_speed = 1.5;       // m/s: slower tracks aren't reported as moving
  bool hungarian = true;        // false: greedy
};

// Returns close to each other and equally fast are one thing. The nearest one stands for the group.
inline std::vector<Detection> group(const std::vector<Detection>& returns, const TrackingSettings& set) {
  std::vector<Detection> groups;
  std::vector<char> done(returns.size(), 0);
  for (std::size_t first = 0; first < returns.size(); ++first) {
    if (done[first]) continue;
    std::vector<std::size_t> members{first};
    done[first] = 1;
    for (std::size_t k = 0; k < members.size(); ++k) {  // members grows while it is walked through
      const Detection& a = returns[members[k]];
      for (std::size_t j = 0; j < returns.size(); ++j) {
        const Detection& b = returns[j];
        if (done[j]) continue;
        const double distance = std::hypot(a.range * std::cos(a.angle) - b.range * std::cos(b.angle),
                                           a.range * std::sin(a.angle) - b.range * std::sin(b.angle));
        if (a.clear == b.clear && distance < set.group_distance && std::abs(a.rate - b.rate) < set.group_rate) {
          members.push_back(j);
          done[j] = 1;
        }
      }
    }
    Detection nearest = returns[first];
    for (std::size_t j : members)
      if (returns[j].range < nearest.range) nearest = returns[j];
    nearest.returns = static_cast<int>(members.size());
    groups.push_back(nearest);
  }
  return groups;
}

struct Track {
  int id;
  CarTracker filter;
  double born, seen;  // s
  int detections = 1;  // with a usable rate
  bool confirmed = false;
};

class MultiTracker {
 public:
  explicit MultiTracker(TrackingSettings settings = {}) : set_(settings) {}

  // One scan of one radar, with only the detections of moving things.
  void add_scan(double t, const RadarPose& radar, const std::vector<Detection>& found) {
    for (Track& track : tracks_) track.filter.predict(t - t_);
    t_ = t;

    // The cost of every pair of track and detection.
    std::vector<std::vector<double>> cost(tracks_.size(), std::vector<double>(found.size(), kImpossible));
    for (std::size_t i = 0; i < tracks_.size(); ++i)
      for (std::size_t j = 0; j < found.size(); ++j) cost[i][j] = pair_cost(tracks_[i], found[j], radar);
    const std::vector<int> partner = set_.hungarian ? assign(cost) : assign_greedy(cost);

    std::vector<char> used(found.size(), 0);
    for (std::size_t i = 0; i < partner.size(); ++i) {
      if (partner[i] < 0) continue;
      Track& track = tracks_[i];
      update(track.filter, found[partner[i]], radar);
      track.seen = t;
      if (found[partner[i]].clear && ++track.detections >= set_.confirm_after) track.confirmed = true;
      used[partner[i]] = 1;
    }

    // Whatever nobody claims may be a new car.
    for (std::size_t j = 0; j < found.size(); ++j) {
      if (used[j] || !found[j].clear) continue;
      const Detection& d = found[j];
      CarTracker filter(d.range + set_.to_center, d.angle, radar, set_.accel_sigma);
      filter.update_rate(d.rate, set_.rate_sigma, radar);
      tracks_.push_back({next_id_++, filter, t, t});
    }
    std::erase_if(tracks_, [&](const Track& track) {
      return t - track.seen > (track.confirmed ? set_.drop_after : set_.drop_new_after);
    });
    merge();
  }

  const std::vector<Track>& tracks() const { return tracks_; }

  // The tracks worth telling others about: confirmed and moving.
  bool reported(const Track& track) const {
    return track.confirmed && std::hypot(track.filter.state()[2], track.filter.state()[3]) > set_.min_speed;
  }

 private:
  // Large cars reflect at several places and get several tracks. Keep the one with more detections.
  void merge() {
    std::erase_if(tracks_, [&](const Track& a) {
      return std::any_of(tracks_.begin(), tracks_.end(), [&](const Track& b) {
        const Vec4 &s = a.filter.state(), &r = b.filter.state();
        const bool weaker = a.detections < b.detections || (a.detections == b.detections && a.id > b.id);
        return b.confirmed && weaker && std::hypot(s[0] - r[0], s[1] - r[1]) < set_.merge_distance &&
               std::hypot(s[2] - r[2], s[3] - r[3]) < set_.merge_speed;
      });
    });
  }

  void update(CarTracker& filter, const Detection& d, const RadarPose& radar) const {
    const double range = d.range + set_.to_center;
    filter.update_range(range, set_.range_sigma, radar);
    filter.update_angle(d.angle, std::hypot(set_.angle_sigma, set_.spot_sigma / range), radar);
    if (d.clear) filter.update_rate(d.rate, set_.rate_sigma, radar);
  }

  // Try the update on a copy of the filter, and see how surprised it is.
  double pair_cost(const Track& track, const Detection& d, const RadarPose& radar) const {
    CarTracker copy = track.filter;
    copy.take_fit();
    update(copy, d, radar);
    const Fit fit = copy.take_fit();
    if (fit.surprise > (d.clear ? set_.max_surprise_rate : set_.max_surprise)) return kImpossible;
    return fit.surprise + fit.log_volume;
  }

  TrackingSettings set_;
  std::vector<Track> tracks_;
  double t_ = 0;
  int next_id_ = 1;
};
