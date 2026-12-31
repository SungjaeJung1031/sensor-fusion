// Writes a small radar file by hand and reads it back, and checks the coordinate changes.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <numbers>

#include "check.hpp"
#include "fusion/frames.hpp"
#include "fusion/radar_file.hpp"

// The same fields as in the file, the obvious way.
struct Natural {
  float x, y, z;
  std::int8_t dyn_prop;
  std::int16_t id;
  float rcs, vx, vy, vx_comp, vy_comp;
  std::int8_t quality, ambig_state, x_rms, y_rms, invalid_state, pdh0, vx_rms, vy_rms;
};
static_assert(sizeof(Natural) == 44 && kRecordSize == 43);
static_assert(offsetof(Natural, id) == 14);  // 13 in the file

template <class T>
void put(std::string& out, T value) {
  char bytes[sizeof value];
  std::memcpy(bytes, &value, sizeof value);
  out.append(bytes, sizeof value);
}

std::string record(float x, float vx, std::int8_t dyn_prop) {
  std::string r;
  for (float v : {x, 2.0f, 0.0f}) put(r, v);
  put(r, dyn_prop);
  put(r, std::int16_t{7});
  for (float v : {5.0f, vx, 0.5f, 0.0f, 0.0f}) put(r, v);
  for (int v : {1, 3, 19, 19, 0, 1, 16, 3}) put(r, static_cast<std::int8_t>(v));
  CHECK(r.size() == kRecordSize);
  return r;
}

void write(const std::filesystem::path& path, const std::string& body, int points) {
  std::ofstream f(path, std::ios::binary);
  f << "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
       "SIZE 4 4 4 1 2 4 4 4 4 4 1 1 1 1 1 1 1 1\nPOINTS "
    << points << "\nDATA binary\n"
    << body;
}

bool near(const Point& a, const Point& b) {
  return std::abs(a.x - b.x) < 1e-9 && std::abs(a.y - b.y) < 1e-9 && std::abs(a.z - b.z) < 1e-9;
}

int main() {
  const auto path = std::filesystem::temp_directory_path() / "fusion_radar_file_test.pcd";
  write(path, record(10, -3, 0) + record(20, 4, 1) + '\n', 2);
  const auto r = read_radar_file(path.string());
  CHECK(r.size() == 2);
  CHECK(r[0].x == 10 && r[0].vx == -3 && r[0].vy == 0.5f && r[0].dyn_prop == 0);
  CHECK(r[1].x == 20 && r[1].vx == 4 && r[1].dyn_prop == 1 && r[1].ambig_state == 3 && r[1].invalid_state == 0);

  write(path, record(10, -3, 0), 2);  // one return is missing
  bool refused = false;
  try {
    (void)read_radar_file(path.string());
  } catch (const std::runtime_error&) {
    refused = true;
  }
  CHECK(refused);
  std::filesystem::remove(path);

  // A sensor 1 m left of the center that looks to the left, on a car at (100, 50) that also points left.
  const double h = std::numbers::sqrt2 / 2;
  const Placement sensor{{0, 1, 0.5}, {h, 0, 0, h}}, car{{100, 50, 0}, {h, 0, 0, h}};
  CHECK(near(sensor.to_outer({10, 0, 0}), {0, 11, 0.5}));
  CHECK(near(car.to_outer(sensor.to_outer({10, 0, 0})), {89, 50, 0.5}));
  const Placement tilted{{1, 2, 3}, {0.5, 0.5, 0.5, 0.5}};  // turns x into y, y into z, z into x
  CHECK(near(tilted.to_outer({1, 0, 0}), {1, 3, 3}));
  CHECK(near(tilted.to_inner(tilted.to_outer({4, -5, 6})), {4, -5, 6}));
  std::puts("OK");
}
