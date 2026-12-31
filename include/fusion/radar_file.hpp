#pragma once
// Reads the radar files of nuScenes: a text header, then packed binary records. Post:
// https://sungjaejung1031.github.io/blog/scientific-computing/reading-nuscenes
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// The fields a tracker needs. The file has 18.
struct RadarReturn {
  float x, y, z;               // m, in radar coordinates: x ahead, y to the left
  float vx, vy;                // m/s, the measured rate as a vector along the line of sight
  std::int8_t dyn_prop;        // 0, 2, 6: moving; 1, 3, 5, 7: standing or stopped
  std::int8_t ambig_state;     // 3: the rate is unambiguous
  std::int8_t invalid_state;   // 0: valid
};

inline constexpr std::size_t kRecordSize = 43;  // bytes per return in the file

// Copies a value out of raw bytes, whatever their alignment.
template <class T>
T read_at(const char* bytes) {
  T value;
  std::memcpy(&value, bytes, sizeof value);
  return value;
}

inline RadarReturn parse_return(const char* r) {
  return {read_at<float>(r + 0),        read_at<float>(r + 4),        read_at<float>(r + 8),
          read_at<float>(r + 19),       read_at<float>(r + 23),       read_at<std::int8_t>(r + 12),
          read_at<std::int8_t>(r + 36), read_at<std::int8_t>(r + 39)};
}

inline std::vector<RadarReturn> read_radar_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open " + path);

  std::size_t count = 0;
  bool sizes_ok = false;
  std::string line;
  while (std::getline(file, line) && line != "DATA binary") {
    std::istringstream words(line);
    std::string key;
    words >> key;
    if (key == "POINTS") words >> count;
    if (key == "SIZE") {
      std::size_t sum = 0, size = 0;
      while (words >> size) sum += size;
      sizes_ok = sum == kRecordSize;
    }
  }
  if (!file || !sizes_ok) throw std::runtime_error("not the expected radar format: " + path);

  const std::vector<char> body((std::istreambuf_iterator<char>(file)), {});
  if (body.size() / kRecordSize < count) throw std::runtime_error("file ends too early: " + path);

  std::vector<RadarReturn> returns;
  returns.reserve(count);
  for (std::size_t i = 0; i < count; ++i) returns.push_back(parse_return(body.data() + i * kRecordSize));
  return returns;
}
