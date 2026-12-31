// Radars and cameras as in fuse_camera, with better distances for what the cameras see.
//   build/better_distance data/scenes scene-1077 [more scenes] [--cues cues.csv]
//
// --cues writes the distance of every box by each method. The input comes from tools/extract_cues.py.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "fusion/car_distance.hpp"
#include "scenes.hpp"

struct Cue {
  double score, direction, half_width, down, tall, growth, true_road;
  int kind, cut, points, age;
  std::string box;  // left, top, right, bottom in pixels, only passed on
};
struct Photo {
  double t, x, y, vx, vy, height;
  int camera;
  std::vector<Cue> cars;
};

std::vector<Photo> read_photos(const std::string& path) {
  std::vector<Photo> photos;
  std::ifstream in(path);
  std::istringstream row;
  std::string header;
  std::getline(in, header);
  while (next_row(in, row)) {
    Photo p{};
    Cue c{};
    row >> p.t >> p.camera >> p.x >> p.y >> p.vx >> p.vy >> p.height >> c.score >> c.kind >> c.direction >> c.half_width >> c.down >> c.tall >>
        c.cut >> c.growth >> c.points >> c.age >> c.true_road;
    std::string side;
    while (row >> side) c.box += "," + side;
    if (photos.empty() || photos.back().t != p.t || photos.back().camera != p.camera) photos.push_back(p);
    if (c.score > 0) photos.back().cars.push_back(c);
  }
  return photos;
}

struct Drive {
  std::string name;
  Scene scene;
  std::vector<Photo> photos;
};

enum class Method { flat_road, true_road, tilted_road, car_height, road_and_height };

struct Variant {
  Method method = Method::flat_road;
  double growth_sigma = 0;   // 1/s; 0: not used
  int carried_photos = 0;    // how many photos the flow may carry a box that the network lost
  double blind_below = 0;    // see TrackingSettings
  bool camera_alone = false; // cars that no radar has seen are tracked and reported, too
};

Score run(const Drive& drive, const Variant& v, std::ofstream* out = nullptr) {
  TrackingSettings set;  // as in fuse_camera, plus the new ones
  set.hold = 0.5;
  set.enough_alone = 40;
  set.carry = 1.0;
  set.use_ambiguous = set.ambiguous_needs_camera = true;
  set.blind_below = v.blind_below;
  if (v.camera_alone) {
    set.camera_starts = true;
    set.photos_alone = 24;
    set.sure_speed = 7;
  }
  MultiTracker tracker(set);
  RoadTilt tilts[6];  // one for each camera: the road ahead isn't the road behind
  std::map<int, int> last_track;
  Score score;
  auto next = drive.scene.objects.begin();
  std::size_t photo = 0;
  const std::vector<Scan>& scans = drive.scene.scans;
  for (std::size_t i = 0; i < scans.size(); ++i) {
    const Scan& scan = scans[i];
    for (; photo < drive.photos.size() && drive.photos[photo].t <= scan.t; ++photo) {
      const Photo& p = drive.photos[photo];
      RoadTilt& tilt = tilts[p.camera];
      tilt.predict(p.t);
      std::vector<Sighting> seen;
      std::vector<const Cue*> cues;
      std::vector<std::string> lines;
      for (const Cue& c : p.cars) {
        if (c.age > v.carried_photos) continue;
        Distance flat, truth, road, height = from_height(c.tall, c.kind);
        if ((c.cut & 2) == 0) {  // the lower edge is in the photo
          flat = {on_road(c.down, p.height).meters, 0.3};
          truth = {on_road(c.down, p.height - (c.true_road < 5 ? c.true_road : 0)).meters, 0.2};
          road = on_road(c.down - tilt.angle(), p.height, v.method == Method::tilted_road ? 0.2 : 0.3, tilt.sigma());
        } else {
          height = {};
        }
        const Distance both = combine(road, height);
        if (out != nullptr) {
          std::ostringstream line;
          line << drive.name << ',' << p.t << ',' << p.camera << c.box << ',' << c.score << ',' << c.kind << ',' << c.age << ',' << c.direction << ','
               << p.x << ',' << p.y << ',' << (c.cut & 1) << ',' << flat.meters << ',' << truth.meters << ',' << road.meters << ',' << height.meters << ','
               << both.meters << ',' << tilt.angle();
          lines.push_back(line.str());
        }
        const Distance d = v.method == Method::flat_road ? flat : v.method == Method::true_road ? truth : v.method == Method::tilted_road ? road
                         : v.method == Method::car_height ? height : both;
        const bool grows = v.growth_sigma > 0 && c.points >= 8 && c.cut == 0;
        seen.push_back({c.direction, c.half_width, d.meters, (c.cut & 1) != 0, d.sigma, c.growth, grows ? v.growth_sigma : 0});
        cues.push_back(&c);
      }
      const std::vector<int> owner = tracker.add_photo(p.t, p.x, p.y, seen, p.vx, p.vy);

      // Cars that a radar has just measured show how the road is tilted.
      for (std::size_t k = 0; k < owner.size(); ++k) {
        const auto track = std::find_if(tracker.tracks().begin(), tracker.tracks().end(), [&](const Track& t) { return t.id == owner[k]; });
        const bool known = track != tracker.tracks().end() && track->detections >= 10 && p.t - track->radar < 0.15;
        if (known && cues[k]->cut == 0 && cues[k]->age == 0)
          tilt.learn(cues[k]->down, p.height, expected_range(track->filter.state(), {p.x, p.y}).value);
        const bool seen_by_radar = track != tracker.tracks().end() && track->detections > 0;
        if (out != nullptr) *out << lines[k] << ',' << seen_by_radar << '\n';
      }
    }
    tracker.add_scan(scan.t, scan.radar, group(moving(scan, set, false), set));
    while (next != drive.scene.objects.end() && (i + 1 == scans.size() || scans[i + 1].t > next->first)) {
      if (next->first >= kWarmUp && next->first <= scan.t + 0.1) compare(tracker, next->second, scan, last_track, score);
      ++next;
    }
  }
  return score;
}

int main(int argc, char** argv) {
  std::vector<Drive> drives;
  std::string cues;
  for (int i = 2; i < argc; ++i) {
    if (std::strcmp(argv[i], "--cues") == 0 && i + 1 < argc) {
      cues = argv[++i];
      continue;
    }
    const std::string path = std::string(argv[1]) + "/" + argv[i];
    drives.push_back({argv[i], read_scene(path), read_photos(path + "_cues.csv")});
    if (drives.back().scene.scans.empty() || drives.back().photos.empty()) return std::printf("no data for %s\n", argv[i]), 1;
  }
  if (drives.empty()) return std::puts("usage: better_distance data/scenes scene-1077 [more scenes] [--cues cues.csv]"), 2;
  const auto report = [&](const char* name, const Variant& v) {
    Score sum;
    for (const Drive& drive : drives) sum += run(drive, v);
    print(name, sum);
  };
  report("flat road", {});
  report("true height of the road", {.method = Method::true_road});
  report("tilted road", {.method = Method::tilted_road});
  report("height of the car", {.method = Method::car_height});
  report("tilt and height", {.method = Method::road_and_height});
  report("flat, growth used", {.growth_sigma = 0.5});
  report("flat, boxes carried", {.carried_photos = 3});
  report("tilt, height, eyesight", {.method = Method::road_and_height, .blind_below = 0.75});
  report("true road, camera alone", {.method = Method::true_road, .camera_alone = true});
  if (!cues.empty()) {
    std::ofstream out(cues);
    out << "scene,time_s,camera,left,top,right,bottom,score,kind,age,direction,camera_x,camera_y,cut,flat,truth,tilt,height,both,angle,radar\n";
    for (const Drive& drive : drives) run(drive, {.method = Method::road_and_height}, &out);
  }
}
