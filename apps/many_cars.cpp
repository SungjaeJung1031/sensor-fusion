// Tracks all moving things around the own car, and compares the result with the annotations.
//   build/many_cars data/scenes scene-1077 [more scenes] [--trace trace.csv]
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "scenes.hpp"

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
