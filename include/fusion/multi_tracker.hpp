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

// One car in a photo.
struct Sighting {
  double direction;   // rad, on the ground, from the camera to the middle of the box
  double half_width;  // rad
  double distance;    // m, from the lower edge of the box: rough. 0: unknown
  bool cut;           // the car reaches the left or right edge of the photo, so its middle is unknown
  double distance_sigma = 0;  // of the distance; 0: as in the settings
  double growth = 0;          // 1/s, how fast the car grows in the photos
  double growth_sigma = 0;    // 1/s; 0: not measured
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

  // For photos. Without any, nothing here changes the tracking except `hold`.
  double sight_angle_sigma = 0.006;     // rad
  double sight_side_sigma = 0.6;        // m: the middle of the box isn't exactly the middle of the car
  double distance_sigma = 0.3;          // of the distance: a slope or a hidden wheel changes it a lot
  double max_surprise_sight = 9.2;      // of direction and distance
  bool camera_steers = true;            // directions correct the filters
  bool camera_starts = false;           // a sighting that nobody claims starts a track
  bool ambiguous_needs_camera = false;  // ambiguous returns only continue tracks that a camera sees
  double sees_now = 0.3;                // s since the last photo with the car
  double radar_is_old = 0.3;            // s without radar: from then on, the distance from the photo is used
  int confirm_scans = 20;               // radar detections of any kind, if a camera sees the car as well
  double sure_speed = 5;                // sigmas above zero, for tracks without enough clear Doppler
  int enough_alone = 0;                 // clear detections: with fewer, a camera must have seen the car ...
  double witness_time = 1.0;            // ... in this time, in s
  double blind_below = 0;               // if the cameras see a smaller part of the well-known cars, no witness is asked
  double hold = kNoGate;                // s without radar, until a track isn't reported anymore
  double carry = 0;                     // the same while a camera sees the car, if it's a well-known one:
  int well_known = 20;                  // clear detections
  int photos_alone = 0;                 // photos after which a track is reported without radar; 0: never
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
  int scans = 1;        // with any radar detection
  int photos = 0;       // in which a camera saw it
  double photo = -1e9;  // s, the time of the last one
  double radar = -1e9;  // s, the time of the last radar detection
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
      if (track.detections >= set_.well_known) {  // a radar is sure of this car: a chance to test the cameras
        const double seen = t - track.photo < set_.witness_time ? 1 : 0;
        eyesight_ += 0.02 * (seen - eyesight_);
      }
      track.seen = track.radar = t;
      ++track.scans;
      if (found[partner[i]].clear) ++track.detections;
      confirm(track);
      used[partner[i]] = 1;
    }

    // Whatever nobody claims may be a new car.
    for (std::size_t j = 0; j < found.size(); ++j) {
      if (used[j] || !found[j].clear) continue;
      const Detection& d = found[j];
      CarTracker filter(d.range + set_.to_center, d.angle, radar, set_.accel_sigma);
      filter.update_rate(d.rate, set_.rate_sigma, radar);
      tracks_.push_back({next_id_++, filter, t, t});
      tracks_.back().radar = t;
    }
    clean(t);
  }

  // The cars in one photo. place is where the camera was. Returns the track of each car, or 0.
  std::vector<int> add_photo(double t, double place_x, double place_y, const std::vector<Sighting>& seen,
                             double vx = 0, double vy = 0) {
    for (Track& track : tracks_) track.filter.predict(t - t_);
    t_ = t;
    const RadarPose camera{place_x, place_y, 0, vx, vy};  // directions are already on the ground

    std::vector<std::vector<double>> cost(tracks_.size(), std::vector<double>(seen.size(), kImpossible));
    for (std::size_t i = 0; i < tracks_.size(); ++i)
      for (std::size_t j = 0; j < seen.size(); ++j) cost[i][j] = sight_cost(tracks_[i], seen[j], camera);
    const std::vector<int> partner = assign(cost);

    std::vector<int> owner(seen.size(), 0);
    for (std::size_t i = 0; i < partner.size(); ++i) {
      if (partner[i] < 0) continue;
      Track& track = tracks_[i];
      if (set_.camera_steers) update(track.filter, seen[partner[i]], camera, t - track.radar > set_.radar_is_old);
      track.seen = track.photo = t;
      ++track.photos;
      confirm(track);
      owner[partner[i]] = track.id;
    }
    for (std::size_t j = 0; j < seen.size(); ++j) {
      if (owner[j] != 0 || seen[j].cut || seen[j].distance <= 0 || !set_.camera_starts) continue;
      owner[j] = next_id_;
      Track track{next_id_++, CarTracker(seen[j].distance, seen[j].direction, camera, set_.accel_sigma), t, t, 0};
      track.filter.blur_along(seen[j].direction, relative_sigma(seen[j]) * seen[j].distance);
      track.photos = 1;
      track.scans = 0;
      track.photo = t;
      tracks_.push_back(track);
    }
    clean(t);
    return owner;
  }

  const std::vector<Track>& tracks() const { return tracks_; }

  // The part of the well-known cars that the cameras have seen lately, 0 to 1.
  double eyesight() const { return eyesight_; }

  // The tracks worth telling others about: confirmed and moving.
  bool reported(const Track& track) const {
    const double speed = std::hypot(track.filter.state()[2], track.filter.state()[3]);
    if (!track.confirmed || speed <= set_.min_speed) return false;

    // A radar also sees cars in reflections. Until it has seen enough, it needs a witness.
    if (track.detections < set_.enough_alone && t_ - track.photo > set_.witness_time && eyesight_ >= set_.blind_below) return false;

    // A car that no radar has seen: the camera must have followed it for a while, and it must clearly move.
    if (set_.photos_alone > 0 && track.photos >= set_.photos_alone && t_ - track.photo < set_.sees_now &&
        speed > set_.sure_speed * track.filter.speed_sigma())
      return true;

    // Without radar, the distance is a guess. A camera can carry a well-known car for a while.
    const bool carried = track.detections >= set_.well_known && t_ - track.photo < set_.sees_now;
    if (t_ - track.radar > (carried ? std::max(set_.carry, set_.hold) : set_.hold)) return false;

    return track.detections >= set_.confirm_after || speed > set_.sure_speed * track.filter.speed_sigma();
  }

 private:
  void confirm(Track& track) const {
    if (track.detections >= set_.confirm_after || (track.photos >= 3 && track.scans >= set_.confirm_scans) ||
        (set_.photos_alone > 0 && track.photos >= set_.photos_alone))
      track.confirmed = true;
  }

  void clean(double t) {
    std::erase_if(tracks_, [&](const Track& track) {
      return t - track.seen > (track.confirmed ? set_.drop_after : set_.drop_new_after);
    });
    merge();
  }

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

  // The distance only matters as long as no radar has measured a better one.
  void update(CarTracker& filter, const Sighting& s, const RadarPose& camera, bool with_distance) const {
    const double range = expected_range(filter.state(), camera).value;
    const double sigma = std::hypot(set_.sight_angle_sigma, set_.sight_side_sigma / std::max(range, 3.0));
    filter.update_angle(s.direction, s.cut ? std::max(sigma, s.half_width) : sigma, camera);
    if (with_distance && !s.cut && s.distance > 0) filter.update_range(s.distance, relative_sigma(s) * s.distance, camera);
    if (s.growth_sigma > 0) filter.update_growth(s.growth, s.growth_sigma, camera);
  }

  double relative_sigma(const Sighting& s) const { return s.distance_sigma > 0 ? s.distance_sigma : set_.distance_sigma; }

  double sight_cost(const Track& track, const Sighting& s, const RadarPose& camera) const {
    CarTracker copy = track.filter;
    copy.take_fit();
    update(copy, s, camera, true);
    const Fit fit = copy.take_fit();
    return fit.surprise > set_.max_surprise_sight ? kImpossible : fit.surprise + fit.log_volume;
  }

  // Try the update on a copy of the filter, and see how surprised it is.
  double pair_cost(const Track& track, const Detection& d, const RadarPose& radar) const {
    if (!d.clear && set_.ambiguous_needs_camera && t_ - track.photo > set_.sees_now) return kImpossible;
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
  double eyesight_ = 1;
  int next_id_ = 1;
};
