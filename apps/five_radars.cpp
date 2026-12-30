// Tracks an oncoming car with all radars, and shows what each shortcut costs. Uses the data written
// by tools/extract_passing_car.py.
//   build/five_radars data/passing_car.csv [trace.csv]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numbers>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "fusion/car_tracker.hpp"

constexpr double kDegree = std::numbers::pi / 180;
constexpr double kAccelSigma = 1.0;    // m/s^2
constexpr double kRangeSigma = 0.4;    // m
constexpr double kAngleSigma = 1.0 * kDegree;
constexpr double kSpotSigma = 0.5;     // m sideways: the reflecting spot moves around on the car
constexpr double kRateSigma = 0.2;     // m/s
constexpr double kToCenter = 1.4;      // m from the reflecting spot to the center of the car
constexpr int kFront = 0;

struct Scan {
  double t;
  int radar;
  Mount mount;
  OwnPose own;
  double range, angle, rate;  // range 0: the car wasn't seen
  bool clear;                 // the radar says that the rate is unambiguous
  double true_x, true_y, true_vx, true_vy;
};

std::vector<Scan> read_csv(const char* path) {
  std::ifstream in(path);
  std::string line;
  std::getline(in, line);  // header
  std::vector<Scan> scans;
  while (std::getline(in, line)) {
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    Scan s{};
    row >> s.t >> s.radar >> s.mount.x >> s.mount.y >> s.mount.yaw >> s.own.x >> s.own.y >> s.own.yaw >> s.own.vx >>
        s.own.vy >> s.own.turn >> s.range >> s.angle >> s.rate >> s.clear >> s.true_x >> s.true_y >> s.true_vx >>
        s.true_vy;
    if (row) scans.push_back(s);
  }
  return scans;
}

struct Settings {
  bool front_only = false;
  bool one_time_per_cycle = false;  // pretend that all radars measure when the front radar does
  bool ignore_places = false;       // pretend that all radars sit at the car's reference point
  bool use_flag = true;             // skip rates that the radar marks as ambiguous
  double gate = 4;                  // sigmas
  double to_center = kToCenter;
};

struct Point {
  double t;
  bool measured;
  Vec4 s;
  double pxx, pxy, pyy;
  double error, velocity_error;
};

struct Run {
  std::vector<Point> points;
  int skipped = 0;
};

Run run(const std::vector<Scan>& scans, const Settings& set) {
  Run out;
  std::optional<CarTracker> f;
  const Scan* cycle = nullptr;
  double last = 0;
  for (const Scan& z : scans) {
    if (z.radar == kFront) cycle = &z;
    if (cycle == nullptr) continue;
    const Scan& when = set.one_time_per_cycle ? *cycle : z;
    Mount mount = z.mount;
    if (set.ignore_places) mount.x = mount.y = 0;
    const RadarPose radar = radar_pose(when.own, mount);
    const bool measured = z.range > 0 && (!set.front_only || z.radar == kFront);
    if (!f && !measured) continue;

    const double range = z.range + set.to_center;
    if (!f)
      f.emplace(range, z.angle, radar, kAccelSigma);
    else
      f->predict(when.t - last);
    last = when.t;
    if (measured) {
      const double angle_sigma = std::hypot(kAngleSigma, kSpotSigma / range);
      out.skipped += !f->update_range(range, kRangeSigma, radar, set.gate);
      out.skipped += !f->update_angle(z.angle, angle_sigma, radar, set.gate);
      if (z.clear || !set.use_flag) out.skipped += !f->update_rate(z.rate, kRateSigma, radar, set.gate);
    }
    const Vec4& s = f->state();
    const Mat4& p = f->covariance();
    out.points.push_back({when.t, measured, s, p[0][0], p[0][1], p[1][1],
                          std::hypot(s[0] - when.true_x, s[1] - when.true_y),
                          std::hypot(s[2] - when.true_vx, s[3] - when.true_vy)});
  }
  return out;
}

void report(const char* name, const Run& r) {
  double e2 = 0, v2 = 0, worst = 0;
  int n = 0, used = 0;
  for (const Point& p : r.points) {
    used += p.measured;
    if (p.t < 1) continue;  // still settling
    e2 += p.error * p.error;
    v2 += p.velocity_error * p.velocity_error;
    worst = std::max(worst, p.error);
    ++n;
  }
  std::printf("%-34s %3d measurements, %3d skipped  position %5.2f m, worst %5.2f, at the end %5.2f  velocity %5.2f m/s\n",
              name, used, r.skipped, std::sqrt(e2 / n), worst, r.points.back().error, std::sqrt(v2 / n));
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::puts("usage: five_radars data/passing_car.csv [trace.csv]");
    return 2;
  }
  const std::vector<Scan> scans = read_csv(argv[1]);
  if (scans.size() < 2) {
    std::printf("no data in %s\n", argv[1]);
    return 1;
  }
  const Run all = run(scans, {}), front = run(scans, {.front_only = true});
  const Run naive = run(scans, {.use_flag = false, .gate = kNoGate});
  report("all radars", all);
  report("front radar only", front);
  report("no flag, no gate", naive);
  report("flag only", run(scans, {.gate = kNoGate}));
  report("gate only", run(scans, {.use_flag = false}));
  report("no Doppler at all", [&] {
    std::vector<Scan> without = scans;
    for (Scan& z : without) z.clear = false;
    return run(without, {});
  }());
  report("one time per cycle", run(scans, {.one_time_per_cycle = true}));
  report("places of the radars ignored", run(scans, {.ignore_places = true}));
  report("spot taken as the center", run(scans, {.to_center = 0}));

  if (argc > 2) {
    std::ofstream out(argv[2]);
    out << "t,x,y,vx,vy,pxx,pxy,pyy,error,front_x,front_y,front_error,naive_x,naive_y,naive_error\n";
    // All three start with the first front scan that shows the car, so their rows match.
    for (std::size_t i = 0; i < all.points.size(); ++i) {
      const Point &p = all.points[i], &a = front.points[i], &b = naive.points[i];
      out << p.t << ',' << p.s[0] << ',' << p.s[1] << ',' << p.s[2] << ',' << p.s[3] << ',' << p.pxx << ',' << p.pxy
          << ',' << p.pyy << ',' << p.error << ',' << a.s[0] << ',' << a.s[1] << ',' << a.error << ',' << b.s[0] << ','
          << b.s[1] << ',' << b.error << '\n';
    }
  }
}
