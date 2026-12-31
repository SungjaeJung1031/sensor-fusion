// Tracks all moving cars with five radars and six cameras, and compares the result with the annotations.
//   build/fuse_camera data/scenes scene-1077 [more scenes] [--trace trace.csv]
//
// --trace also writes trace.csv.photos: every box in every photo, and the track it belongs to.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "scenes.hpp"

struct Photo {
  double t, x, y;  // when, and where the camera was
  int camera;
  struct Car {
    double score;
    Sighting sighting;
    std::string box;  // left, top, right, bottom in pixels, only passed on
  };
  std::vector<Car> cars;
};

std::vector<Photo> read_photos(const std::string& path) {
  std::vector<Photo> photos;
  std::ifstream in(path);
  std::istringstream row;
  std::string header;
  std::getline(in, header);
  int last = -1;
  while (next_row(in, row)) {
    double t, own_x, own_y, own_yaw, x, y, score;
    int camera, cut;
    Sighting s{};
    row >> t >> camera >> own_x >> own_y >> own_yaw >> x >> y >> score >> s.direction >> s.half_width >> s.distance >> cut;
    std::string side, box;
    while (row >> side) box += "," + side;
    s.cut = (cut & 3) != 0;
    if (photos.empty() || photos.back().t != t || camera != last) photos.push_back({t, x, y, camera, {}});
    last = camera;
    if (score > 0) photos.back().cars.push_back({score, s, box});
  }
  return photos;
}

struct Drive {
  Scene scene;
  std::vector<Photo> photos;
};

// The settings of the radar tracker stay as they are. These were chosen on the five tuning scenes.
struct Variant {
  double min_score = 0.3;
  bool camera = true, ambiguous = true, steers = true, starts = false;
  int enough_alone = 40;
  double hold = 0.5, carry = 1.0;
};

Score run(const Drive& drive, const Variant& v, std::ofstream* trace = nullptr, std::ofstream* pairs = nullptr) {
  TrackingSettings set;
  set.hold = v.hold;
  if (v.camera) {
    set.camera_steers = v.steers;
    set.camera_starts = v.starts;
    set.enough_alone = v.enough_alone;
    set.carry = v.carry;
    set.use_ambiguous = v.ambiguous;  // offered to the tracker, which takes them only where a camera sees a car
    set.ambiguous_needs_camera = true;
  }
  MultiTracker tracker(set);
  std::map<int, int> last_track;
  Score score;
  auto next = drive.scene.objects.begin();
  std::size_t photo = 0;
  const std::vector<Scan>& scans = drive.scene.scans;
  for (std::size_t i = 0; i < scans.size(); ++i) {
    const Scan& scan = scans[i];
    for (; v.camera && photo < drive.photos.size() && drive.photos[photo].t <= scan.t; ++photo) {
      const Photo& p = drive.photos[photo];
      std::vector<Sighting> seen;
      std::vector<const Photo::Car*> kept;
      for (const Photo::Car& car : p.cars)
        if (car.score >= v.min_score) seen.push_back(car.sighting), kept.push_back(&car);
      const std::vector<int> owner = tracker.add_photo(p.t, p.x, p.y, seen);
      if (pairs != nullptr)
        for (std::size_t k = 0; k < kept.size(); ++k)
          *pairs << p.t << ',' << p.camera << kept[k]->box << ',' << kept[k]->score << ',' << owner[k] << '\n';
    }
    tracker.add_scan(scan.t, scan.radar, group(moving(scan, set, false), set));
    if (trace != nullptr)
      for (const Track& track : tracker.tracks())
        if (tracker.reported(track))
          *trace << i << ',' << track.id << ',' << track.filter.state()[0] << ',' << track.filter.state()[1] << ','
                 << track.filter.state()[2] << ',' << track.filter.state()[3] << ',' << scan.t - track.radar << ','
                 << track.detections << ',' << scan.t - track.photo << '\n';
    while (next != drive.scene.objects.end() && (i + 1 == scans.size() || scans[i + 1].t > next->first)) {
      if (next->first >= kWarmUp && next->first <= scan.t + 0.1) compare(tracker, next->second, scan, last_track, score);
      ++next;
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
  if (names.empty()) return std::puts("usage: fuse_camera data/scenes scene-1077 [more scenes] [--trace trace.csv]"), 2;
  std::vector<Drive> drives;
  for (const std::string& name : names) {
    const std::string path = std::string(argv[1]) + "/" + name;
    drives.push_back({read_scene(path), read_photos(path + "_sightings.csv")});
    if (drives.back().scene.scans.empty() || drives.back().photos.empty()) return std::printf("no data for %s\n", name.c_str()), 1;
  }
  const auto report = [&](const char* name, const Variant& v) {
    Score sum;
    for (const Drive& drive : drives) sum += run(drive, v);
    print(name, sum);
  };
  report("radar only, as in part 4", {.camera = false, .hold = kNoGate});
  report("radar only, 0.5 s", {.camera = false});
  report("radar and cameras", {});
  report("directions not used", {.steers = false});
  report("ambiguous returns not used", {.ambiguous = false});
  report("no witness needed", {.enough_alone = 0});
  report("cars not carried", {.carry = 0});
  report("cameras start tracks", {.starts = true});
  if (!trace_path.empty()) {
    std::ofstream out(trace_path), pairs(trace_path + ".photos");
    pairs << "time_s,camera,left,top,right,bottom,score,track\n";
    out << "scan,track,x,y,vx,vy,no_radar_s,detections,no_photo_s\n";
    run(drives[0], {}, &out, &pairs);
  }
}
