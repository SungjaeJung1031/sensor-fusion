// Runs CarTracker on the radar data written by tools/extract_tracking.py.
//   build/radar_tracker data/tracking.csv [trace.csv]
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "fusion/car_tracker.hpp"

constexpr double kDegree = std::numbers::pi / 180;
constexpr double kRangeSigma = 0.25;          // m
constexpr double kAngleSigma = 1.0 * kDegree;
constexpr double kRateSigma = 0.15;           // m/s
constexpr double kAccelSigma = 1.0;           // m/s^2

struct Scan {
  double t, range, angle, rate;
  RadarPose radar;
  double true_x, true_y, true_vx, true_vy, box_yaw;
};

std::vector<Scan> read_csv(const char* path) {
  std::ifstream in(path);
  std::string line;
  std::getline(in, line);  // header
  std::vector<Scan> scans;
  while (std::getline(in, line)) {
    for (char& c : line)
      if (c == ',') c = ' ';
    std::istringstream row(line);
    Scan s{};
    row >> s.t >> s.range >> s.angle >> s.rate >> s.radar.x >> s.radar.y >> s.radar.yaw >> s.radar.vx >>
        s.radar.vy >> s.true_x >> s.true_y >> s.true_vx >> s.true_vy >> s.box_yaw;
    if (row) scans.push_back(s);
  }
  return scans;
}

struct Point {
  Vec4 s;                 // on the ground
  double pxx, pxy, pyy;   // covariance of the position
};

// The filter works on the ground and knows where the radar is at each scan.
std::vector<Point> on_ground(const std::vector<Scan>& scans, bool use_doppler) {
  CarTracker f(scans[0].range, scans[0].angle, scans[0].radar, kAccelSigma);
  std::vector<Point> out;
  for (std::size_t i = 0; i < scans.size(); ++i) {
    const Scan& z = scans[i];
    if (i > 0) {
      f.predict(z.t - scans[i - 1].t);
      f.update_range(z.range, kRangeSigma, z.radar);
      f.update_angle(z.angle, kAngleSigma, z.radar);
    }
    if (use_doppler) f.update_rate(z.rate, kRateSigma, z.radar);
    out.push_back({f.state(), f.covariance()[0][0], f.covariance()[0][1], f.covariance()[1][1]});
  }
  return out;
}

// The mistake: the filter works in the coordinates of the own car and doesn't know that it moves.
// Its result is moved to the ground afterwards, with or without the effect of the own turn.
std::vector<Point> in_own_car(const std::vector<Scan>& scans, bool add_turn) {
  const RadarPose fixed{};
  CarTracker f(scans[0].range, scans[0].angle, fixed, kAccelSigma);
  std::vector<Point> out;
  for (std::size_t i = 0; i < scans.size(); ++i) {
    const Scan& z = scans[i];
    if (i > 0) {
      f.predict(z.t - scans[i - 1].t);
      f.update_range(z.range, kRangeSigma, fixed);
      f.update_angle(z.angle, kAngleSigma, fixed);
    }
    f.update_rate(z.rate, kRateSigma, fixed);

    const Vec4& s = f.state();
    const double c = std::cos(z.radar.yaw), n = std::sin(z.radar.yaw);
    const double x = s[0] * c - s[1] * n, y = s[0] * n + s[1] * c;
    double vx = s[2] * c - s[3] * n + z.radar.vx, vy = s[2] * n + s[3] * c + z.radar.vy;
    if (add_turn) {
      const std::size_t a = i > 0 ? i - 1 : 0;
      const double turn = (scans[a + 1].radar.yaw - scans[a].radar.yaw) / (scans[a + 1].t - scans[a].t);
      vx -= turn * y;
      vy += turn * x;
    }
    out.push_back({{x + z.radar.x, y + z.radar.y, vx, vy}, 0, 0, 0});
  }
  return out;
}

void report(const char* name, const std::vector<Scan>& scans, const std::vector<Point>& p, double from, double to,
            bool has_velocity = true) {
  double along = 0, along2 = 0, across = 0, across2 = 0, speed2 = 0, heading2 = 0;
  int n = 0;
  for (std::size_t i = 0; i < scans.size(); ++i) {
    const Scan& z = scans[i];
    if (z.t < from || z.t >= to) continue;
    const double lx = z.true_x - z.radar.x, ly = z.true_y - z.radar.y, r = std::hypot(lx, ly);
    const double ex = p[i].s[0] - z.true_x, ey = p[i].s[1] - z.true_y;
    const double a = (ex * lx + ey * ly) / r, c = (ey * lx - ex * ly) / r;
    along += a, along2 += a * a, across += c, across2 += c * c;
    const double vx = p[i].s[2] - z.true_vx, vy = p[i].s[3] - z.true_vy;
    speed2 += vx * vx + vy * vy;
    const double h = wrap_angle(std::atan2(p[i].s[3], p[i].s[2]) - std::atan2(z.true_vy, z.true_vx));
    heading2 += h * h;
    ++n;
  }
  along /= n, across /= n;
  std::printf("  %-34s along %5.2f +- %.2f m  across %5.2f +- %.2f m", name, along,
              std::sqrt(along2 / n - along * along), across, std::sqrt(across2 / n - across * across));
  if (has_velocity)
    std::printf("  velocity %.2f m/s  direction %4.1f deg", std::sqrt(speed2 / n), std::sqrt(heading2 / n) / kDegree);
  std::puts("");
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::puts("usage: radar_tracker data/tracking.csv [trace.csv]");
    return 2;
  }
  const std::vector<Scan> scans = read_csv(argv[1]);
  if (scans.size() < 2) {
    std::printf("no data in %s\n", argv[1]);
    return 1;
  }
  std::vector<Point> raw;
  for (const Scan& z : scans) {
    const double a = z.radar.yaw + z.angle;
    raw.push_back({{z.radar.x + z.range * std::cos(a), z.radar.y + z.range * std::sin(a), 1, 0}, 0, 0, 0});
  }
  const auto ground = on_ground(scans, true), no_doppler = on_ground(scans, false);
  const auto own_speed = in_own_car(scans, false), own_turn = in_own_car(scans, true);
  const double windows[][2] = {{0.5, 3}, {3, 100}, {1, 100}};
  for (const auto& w : windows) {
    std::printf("%.1f s to %.1f s\n", w[0], std::min(w[1], scans.back().t));
    report("radar alone", scans, raw, w[0], w[1], false);
    report("on the ground", scans, ground, w[0], w[1]);
    report("on the ground, without Doppler", scans, no_doppler, w[0], w[1]);
    report("in the own car, speed added", scans, own_speed, w[0], w[1]);
    report("in the own car, speed + turn added", scans, own_turn, w[0], w[1]);
  }
  if (argc > 2) {
    std::ofstream out(argv[2]);
    out << "t,x,y,vx,vy,pxx,pxy,pyy,raw_x,raw_y,own_vx,own_vy,turn_vx,turn_vy\n";
    for (std::size_t i = 0; i < scans.size(); ++i) {
      const Point& p = ground[i];
      out << scans[i].t << ',' << p.s[0] << ',' << p.s[1] << ',' << p.s[2] << ',' << p.s[3] << ',' << p.pxx << ','
          << p.pxy << ',' << p.pyy << ',' << raw[i].s[0] << ',' << raw[i].s[1] << ',' << own_speed[i].s[2] << ','
          << own_speed[i].s[3] << ',' << own_turn[i].s[2] << ',' << own_turn[i].s[3] << '\n';
    }
  }
}
