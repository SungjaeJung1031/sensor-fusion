// Prints the returns of one nuScenes radar file.
//
//   read_radar samples/RADAR_FRONT/NAME.pcd
#include <cmath>
#include <cstdio>
#include <exception>

#include "fusion/radar_file.hpp"

int main(int argc, char** argv) {
  if (argc != 2) return std::fprintf(stderr, "usage: read_radar FILE.pcd\n"), 2;
  try {
    const std::vector<RadarReturn> returns = read_radar_file(argv[1]);
    std::printf("%zu returns\n     x       y    range    rate  dyn_prop  ambig  invalid\n", returns.size());
    for (const RadarReturn& r : returns) {
      const double range = std::hypot(r.x, r.y);
      std::printf("%6.1f  %6.1f  %6.1f  %6.2f  %8d  %5d  %7d\n", r.x, r.y, range, (r.vx * r.x + r.vy * r.y) / range,
                  r.dyn_prop, r.ambig_state, r.invalid_state);
    }
  } catch (const std::exception& error) {
    return std::fprintf(stderr, "%s\n", error.what()), 1;
  }
}
