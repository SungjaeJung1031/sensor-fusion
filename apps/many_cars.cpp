// Tracks all moving things around the own car, and compares the result with the annotations.
//   build/many_cars data/scenes scene-1077 [more scenes] [--trace trace.csv]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "fusion/multi_tracker.hpp"

constexpr double kNear = 60;       // m around the own car that count
constexpr double kMinSpeed = 1.5;  // m/s: slower cars don't count as moving
constexpr double kMatch = 3.0;     // m between a track and the car it follows
constexpr double kWarmUp = 1.0;    // s

struct Return {
  Detection d;
  bool moving;  // what the radar itself says
};
struct Scan {
  double t, own_x, own_y, own_yaw;
  RadarPose radar;
  std::vector<Return> returns;
};
struct Object {
  int id;
  bool vehicle;
  double x, y, yaw, vx, vy, length, width;
  int points;
};
struct Scene {
  std::vector<Scan> scans;
  std::map<double, std::vector<Object>> objects;  // by the time of the annotation
};

bool next_row(std::ifstream& in, std::istringstream& row) {
  std::string line;
  if (!std::getline(in, line)) return false;
  std::replace(line.begin(), line.end(), ',', ' ');
  row.clear();
  row.str(line);
  return true;
}

Scene read_scene(const std::string& prefix) {
  Scene scene;
  std::string header;
  std::istringstream row;
  std::ifstream returns(prefix + "_returns.csv"), objects(prefix + "_objects.csv");
  std::getline(returns, header);
  int last_radar = -1;
  while (next_row(returns, row)) {
    Scan s{};
    Detection d{};
    int radar = 0;
    bool moving = false;
    row >> s.t >> radar >> s.own_x >> s.own_y >> s.own_yaw >> s.radar.x >> s.radar.y >> s.radar.yaw >> s.radar.vx >>
        s.radar.vy >> d.range >> d.angle >> d.rate >> moving >> d.clear;
    if (scene.scans.empty() || scene.scans.back().t != s.t || last_radar != radar) scene.scans.push_back(s);
    last_radar = radar;
    if (d.range == 0) continue;  // a scan without returns
    scene.scans.back().returns.push_back({d, moving});
  }
  std::getline(objects, header);
  while (next_row(objects, row)) {
    double t = 0;
    Object o{};
    row >> t >> o.id >> o.vehicle >> o.x >> o.y >> o.yaw >> o.vx >> o.vy >> o.length >> o.width >> o.points;
    scene.objects[t].push_back(o);
  }
  return scene;
}

struct Score {
  int found = 0, missed = 0, false_tracks = 0, double_tracks = 0, other = 0, switches = 0;
  int unseen = 0;  // missed, and without a radar return in the annotation
  int found_at[3]{}, cars_at[3]{};  // up to 20, 40 and 60 m away
  double error = 0;
  Score& operator+=(const Score& s) {
    found += s.found, missed += s.missed, false_tracks += s.false_tracks, other += s.other;
    double_tracks += s.double_tracks;
    for (int i = 0; i < 3; ++i) found_at[i] += s.found_at[i], cars_at[i] += s.cars_at[i];
    switches += s.switches, unseen += s.unseen, error += s.error;
    return *this;
  }
};

double reach(const Object& o) { return std::max(kMatch, o.length / 2 + 1); }

// Compares the confirmed tracks with the annotated objects at one moment.
void compare(const MultiTracker& tracker, const std::vector<Object>& objects, const Scan& now,
             std::map<int, int>& last_track, Score& score) {
  const auto distance = [](const Track& a, const Object& b) {
    return std::hypot(a.filter.state()[0] - b.x, a.filter.state()[1] - b.y);
  };
  std::vector<const Track*> confirmed;
  for (const Track& track : tracker.tracks())
    if (tracker.reported(track) && std::hypot(track.filter.state()[0] - now.own_x, track.filter.state()[1] - now.own_y) < kNear + 3)
      confirmed.push_back(&track);
  std::vector<const Object*> cars;
  for (const Object& o : objects)
    if (o.vehicle && std::hypot(o.vx, o.vy) > kMinSpeed && std::hypot(o.x - now.own_x, o.y - now.own_y) < kNear)
      cars.push_back(&o);

  std::vector<std::vector<double>> cost(cars.size(), std::vector<double>(confirmed.size(), kImpossible));
  for (std::size_t i = 0; i < cars.size(); ++i)
    for (std::size_t j = 0; j < confirmed.size(); ++j) {
      const double d = distance(*confirmed[j], *cars[i]);
      const auto last = last_track.find(cars[i]->id);
      const bool same = last != last_track.end() && last->second == confirmed[j]->id;
      if (d < reach(*cars[i])) cost[i][j] = same ? d - 1 : d;  // stay with the same track if it still fits
    }
  const std::vector<int> partner = assign(cost);
  std::vector<char> used(confirmed.size(), 0);
  for (std::size_t i = 0; i < cars.size(); ++i) {
    const int ring = std::min(2, static_cast<int>(std::hypot(cars[i]->x - now.own_x, cars[i]->y - now.own_y) / 20));
    ++score.cars_at[ring];
    score.found_at[ring] += partner[i] >= 0;
    if (partner[i] < 0) {
      ++score.missed;
      score.unseen += cars[i]->points == 0;
      continue;
    }
    const Track& track = *confirmed[partner[i]];
    used[partner[i]] = 1;
    ++score.found;
    score.error += distance(track, *cars[i]);
    const auto [last, first_time] = last_track.try_emplace(cars[i]->id, track.id);
    if (!first_time && last->second != track.id) ++score.switches;
    last->second = track.id;
  }
  for (std::size_t j = 0; j < confirmed.size(); ++j) {
    if (used[j] || std::hypot(confirmed[j]->filter.state()[0] - now.own_x, confirmed[j]->filter.state()[1] - now.own_y) > kNear)
      continue;
    // Nobody's track. Is it a second one on a moving car, or on something else that exists, like a cyclist?
    const bool twice = std::any_of(cars.begin(), cars.end(), [&](const Object* o) { return distance(*confirmed[j], *o) < reach(*o); });
    const bool exists = std::any_of(objects.begin(), objects.end(), [&](const Object& o) { return distance(*confirmed[j], o) < reach(o); });
    ++(twice ? score.double_tracks : exists ? score.other : score.false_tracks);
  }
}

// The returns that belong to moving things. The radar's own judgement isn't enough.
std::vector<Detection> moving(const Scan& scan, const TrackingSettings& set, bool trust_radar) {
  std::vector<Detection> out;
  for (const Return& r : scan.returns) {
    const bool own_check = r.d.clear ? std::abs(ground_speed(r.d, scan.radar)) > set.min_ground_speed : set.use_ambiguous;
    if (r.moving && (trust_radar || own_check)) out.push_back(r.d);
  }
  return out;
}

struct Variant {
  TrackingSettings set{};
  bool trust_radar = false, grouping = true;
};

Score run(const Scene& scene, const Variant& v, std::ofstream* trace = nullptr) {
  MultiTracker tracker(v.set);
  std::map<int, int> last_track;
  Score score;
  auto next = scene.objects.begin();
  for (std::size_t i = 0; i < scene.scans.size(); ++i) {
    const Scan& scan = scene.scans[i];
    const std::vector<Detection> found = moving(scan, v.set, v.trust_radar);
    tracker.add_scan(scan.t, scan.radar, v.grouping ? group(found, v.set) : found);
    if (trace != nullptr)
      for (const Track& track : tracker.tracks())
        if (tracker.reported(track))
          *trace << i << ',' << track.id << ',' << track.filter.state()[0] << ',' << track.filter.state()[1] << ','
                 << track.filter.state()[2] << ',' << track.filter.state()[3] << ',' << scan.t - track.seen << '\n';
    while (next != scene.objects.end() && (i + 1 == scene.scans.size() || scene.scans[i + 1].t > next->first)) {
      if (next->first >= kWarmUp && next->first <= scan.t + 0.1) compare(tracker, next->second, scan, last_track, score);
      ++next;
      if (i + 1 < scene.scans.size() && next != scene.objects.end() && scene.scans[i + 1].t <= next->first) break;
    }
  }
  return score;
}

void print(const std::string& name, const Score& s) {
  std::printf("%-26s found %4d of %4d (%2.0f%%)  missed without returns %3d  false %4d  double %4d  other things %4d  switches %3d  score %.2f  error %.2f m\n",
              name.c_str(), s.found, s.found + s.missed, 100.0 * s.found / std::max(1, s.found + s.missed), s.unseen,
              s.false_tracks, s.double_tracks, s.other, s.switches, 1 - (s.missed + s.false_tracks + s.double_tracks + s.switches) / std::max(1.0, double(s.found + s.missed)), s.error / std::max(1, s.found));
}

int main(int argc, char** argv) {
  std::vector<std::string> names;
  std::string trace_path;
  for (int i = 2; i < argc; ++i) {
    if (std::strcmp(argv[i], "--trace") == 0 && i + 1 < argc)
      trace_path = argv[++i];
    else
      names.push_back(argv[i]);
  }
  if (names.empty()) {
    std::puts("usage: many_cars data/scenes scene-1077 [more scenes] [--trace trace.csv]");
    return 2;
  }
  std::vector<Scene> scenes;
  for (const std::string& name : names) {
    scenes.push_back(read_scene(std::string(argv[1]) + "/" + name));
    if (scenes.back().scans.empty()) {
      std::printf("no data for %s\n", name.c_str());
      return 1;
    }
  }
  const auto report = [&](const char* name, const Variant& v) {
    Score sum;
    for (const Scene& scene : scenes) sum += run(scene, v);
    print(name, sum);
  };
  if (scenes.size() > 1)
    for (std::size_t i = 0; i < scenes.size(); ++i) print(names[i], run(scenes[i], {}));
  report("all steps", {});
  Score all;
  for (const Scene& scene : scenes) all += run(scene, {});
  for (int i = 0; i < 3; ++i)
    std::printf("  %2d to %2d m away: found %d of %d\n", 20 * i, 20 * i + 20, all.found_at[i], all.cars_at[i]);
  report("radar's judgement trusted", {.trust_radar = true});
  report("ambiguous returns used", {.set = {.use_ambiguous = true}});
  report("no grouping", {.grouping = false});
  report("greedy pairs", {.set = {.hungarian = false}});
  report("every detection reported", {.set = {.confirm_after = 1}});
  report("no merging", {.set = {.merge_distance = 0}});
  report("dropped after 0.3 s", {.set = {.drop_after = 0.3}});
  report("dropped after 3 s", {.set = {.drop_after = 3}});
  if (!trace_path.empty()) {
    std::ofstream out(trace_path);
    out << "scan,track,x,y,vx,vy,unseen_s\n";
    run(scenes[0], {}, &out);
  }
}
