// Runs RangeFilter on the radar data written by tools/extract_lead_car.py.
//   build/lead_car data/lead_car.csv [trace.csv]
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "fusion/range_filter.hpp"

struct Scan {
  double t, range, rate, true_range, true_rate;
};

std::vector<Scan> read_csv(const char* path) {
  std::ifstream in(path);
  std::string line;
  std::getline(in, line);  // header
  std::vector<Scan> scans;
  while (std::getline(in, line)) {
    std::istringstream row(line);
    Scan s{};
    char comma = 0;
    row >> s.t >> comma >> s.range >> comma >> s.rate >> comma >> s.true_range >> comma >> s.true_rate;
    if (row) scans.push_back(s);
  }
  return scans;
}

constexpr double kRangeSigma = 0.25;  // m
constexpr double kRateSigma = 0.15;   // m/s
constexpr double kWarmUp = 1.0;       // s, not counted in the errors

struct Settings {
  double accel_sigma = 1.0;
  bool use_doppler = false;
  double gap_from = -1, gap_to = -1;  // ignore the radar between these times
};

struct Point {
  double range, rate, range_sigma, rate_sigma;
  // The same after predict() and before the update.
  double prior_range = 0, prior_rate = 0, prior_range_sigma = 0, prior_rate_sigma = 0;
};

std::vector<Point> run(const std::vector<Scan>& scans, const Settings& s) {
  RangeFilter f(scans[0].range, kRangeSigma, s.accel_sigma);
  std::vector<Point> out;
  double t = scans[0].t;
  for (std::size_t i = 0; i < scans.size(); ++i) {
    const Scan& z = scans[i];
    f.predict(z.t - t);
    t = z.t;
    const Point prior{f.range(), f.rate(), f.range_sigma(), f.rate_sigma()};
    const bool lost = z.t >= s.gap_from && z.t < s.gap_to;
    if (!lost && i > 0) f.update_range(z.range, kRangeSigma);
    if (!lost && s.use_doppler) f.update_rate(z.rate, kRateSigma);
    out.push_back({f.range(), f.rate(), f.range_sigma(), f.rate_sigma(), prior.range, prior.rate,
                   prior.range_sigma, prior.rate_sigma});
  }
  return out;
}

struct Errors {
  double bias, spread, rms;
};
template <class F>
Errors errors(const std::vector<Scan>& scans, F error_at) {
  double sum = 0, sum2 = 0;
  int n = 0;
  for (std::size_t i = 0; i < scans.size(); ++i) {
    if (scans[i].t < scans[0].t + kWarmUp) continue;
    const double e = error_at(i);
    sum += e;
    sum2 += e * e;
    ++n;
  }
  const double mean = sum / n;
  return {mean, std::sqrt(sum2 / n - mean * mean), std::sqrt(sum2 / n)};
}

void report(const char* name, const std::vector<Scan>& scans, const std::vector<Point>& p) {
  const Errors r = errors(scans, [&](std::size_t i) { return p[i].range - scans[i].true_range; });
  const Errors v = errors(scans, [&](std::size_t i) { return p[i].rate - scans[i].true_rate; });
  std::printf("%-30s range: bias %5.2f spread %4.2f   rate: rms %5.2f   sigmas %.2f m %.2f m/s\n", name,
              r.bias, r.spread, v.rms, p.back().range_sigma, p.back().rate_sigma);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::puts("usage: lead_car data/lead_car.csv [trace.csv]");
    return 2;
  }
  const std::vector<Scan> scans = read_csv(argv[1]);
  if (scans.size() < 2) {
    std::printf("no data in %s\n", argv[1]);
    return 1;
  }
  std::printf("%zu scans, %.1f s, range %.1f to %.1f m\n", scans.size(), scans.back().t - scans[0].t,
              scans.front().true_range, scans.back().true_range);

  std::vector<Point> raw, diff;
  for (std::size_t i = 0; i < scans.size(); ++i) {
    raw.push_back({scans[i].range, scans[i].rate, 0, 0});
    const std::size_t a = i > 0 ? i - 1 : 0;
    const double dt = scans[a + 1].t - scans[a].t;
    diff.push_back({scans[i].range, (scans[a + 1].range - scans[a].range) / dt, 0, 0});
  }
  report("range differences", scans, diff);
  report("raw radar (range, Doppler)", scans, raw);
  for (const double a : {0.1, 1.0, 10.0}) {
    char name[64];
    std::snprintf(name, sizeof name, "filter, range only, a=%.1f", a);
    report(name, scans, run(scans, {a, false}));
  }
  const auto range_only = run(scans, {1.0, false});
  const auto both = run(scans, {1.0, true});
  report("filter, range + Doppler, a=1.0", scans, both);

  // Lose the radar for two seconds.
  const Settings gap{1.0, true, 2.0, 4.0};
  const auto coast = run(scans, gap);
  std::puts("radar lost from 2.0 to 4.0 s:");
  for (std::size_t i = 1; i < scans.size(); ++i) {
    const bool last_before = scans[i].t >= 2.0 && scans[i - 1].t < 2.0;
    const bool last_in = i + 1 < scans.size() && scans[i].t < 4.0 && scans[i + 1].t >= 4.0;
    const bool back = scans[i].t >= 4.0 && scans[i - 1].t < 4.0;
    if (last_before || last_in || back)
      std::printf("  t %.2f  filter %.2f +- %.2f m  radar %.2f m  rate %.2f +- %.2f\n", scans[i].t,
                  coast[i].range, coast[i].range_sigma, scans[i].range, coast[i].rate,
                  coast[i].rate_sigma);
  }

  if (argc > 2) {
    std::ofstream out(argv[2]);
    out << "t,range,rate,true_range,true_rate,diff_rate,ro_rate,range_f,rate_f,coast_range,coast_sigma,q01,q10,"
           "ro_range,ro_range_s,ro_rate_s,prior_range,prior_range_s,prior_rate,prior_rate_s\n";
    const auto slow = run(scans, {0.1, false}), fast = run(scans, {10.0, false});
    for (std::size_t i = 0; i < scans.size(); ++i)
      out << scans[i].t << ',' << scans[i].range << ',' << scans[i].rate << ',' << scans[i].true_range << ','
          << scans[i].true_rate << ',' << diff[i].rate << ',' << range_only[i].rate << ',' << both[i].range
          << ',' << both[i].rate << ',' << coast[i].range << ',' << coast[i].range_sigma << ','
          << slow[i].rate << ',' << fast[i].rate << ',' << range_only[i].range << ','
          << range_only[i].range_sigma << ',' << range_only[i].rate_sigma << ',' << range_only[i].prior_range
          << ',' << range_only[i].prior_range_sigma << ',' << range_only[i].prior_rate << ','
          << range_only[i].prior_rate_sigma << '\n';
  }
}
