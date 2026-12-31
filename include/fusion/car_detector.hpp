#pragma once
// Everything around the neural network that finds cars in a photo: preparing its input, reading its
// output, and removing double boxes. The network itself runs in apps/find_cars.cpp. Post:
// https://sungjaejung1031.github.io/blog/scientific-computing/finding-cars-in-images
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

struct Box {
  double left, top, right, bottom;  // pixels of the photo, y grows downwards
  double area() const { return std::max(0.0, right - left) * std::max(0.0, bottom - top); }
};

struct Found {
  Box box;
  double score;  // 0 to 1
  int kind;      // class number of the COCO dataset
};

inline constexpr int kKinds = 80, kCar = 2, kBus = 5, kTruck = 7;

// The part of the photo that the network gets to see, and how much it's scaled.
struct View {
  int left, top, width, height;
  double scale;  // network pixels per photo pixel
};

inline View fit(int left, int top, int width, int height, int size) {
  return {left, top, width, height, std::min(double(size) / width, double(size) / height)};
}

struct Photo {
  int width, height;
  std::vector<std::uint8_t> rgb;  // three bytes per pixel, row by row
};

// Scales the view to size x size and changes the order to what the network was trained with: all
// blue values, then all green, then all red. The rest of the square is gray.
inline std::vector<float> network_input(const Photo& photo, const View& view, int size) {
  std::vector<float> input(std::size_t(3) * size * size, 114.0f);
  const int width = int(std::lround(view.width * view.scale)), height = int(std::lround(view.height * view.scale));
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      // The place in the photo, and a weighted average of the four pixels around it.
      const double px = std::clamp((x + 0.5) / view.scale - 0.5, 0.0, view.width - 1.0);
      const double py = std::clamp((y + 0.5) / view.scale - 0.5, 0.0, view.height - 1.0);
      const int x0 = int(px), y0 = int(py), x1 = std::min(x0 + 1, view.width - 1), y1 = std::min(y0 + 1, view.height - 1);
      const double fx = px - x0, fy = py - y0;
      for (int c = 0; c < 3; ++c) {
        auto at = [&](int u, int v) { return photo.rgb[(std::size_t(view.top + v) * photo.width + view.left + u) * 3 + c]; };
        const double value = (1 - fy) * ((1 - fx) * at(x0, y0) + fx * at(x1, y0)) + fy * ((1 - fx) * at(x0, y1) + fx * at(x1, y1));
        input[(std::size_t(2 - c) * size + y) * size + x] = float(value);
      }
    }
  return input;
}

// Reads the network's answers: 85 numbers for each cell of three grids.
inline std::vector<Found> read_answers(const float* answer, const View& view, int size, double min_score) {
  std::vector<Found> found;
  for (int cell : {8, 16, 32}) {
    const int cells = size / cell;
    for (int row = 0; row < cells; ++row)
      for (int column = 0; column < cells; ++column, answer += 5 + kKinds) {
        const float* kinds = answer + 5;
        const int kind = int(std::max_element(kinds, kinds + kKinds) - kinds);
        const double score = answer[4] * kinds[kind];
        if (score < min_score || (kind != kCar && kind != kBus && kind != kTruck)) continue;

        const double x = (answer[0] + column) * cell, y = (answer[1] + row) * cell;
        const double w = std::exp(answer[2]) * cell, h = std::exp(answer[3]) * cell;
        auto to_photo = [&](double value, int start, int length) { return start + std::clamp(value / view.scale, 0.0, double(length)); };
        found.push_back({{to_photo(x - w / 2, view.left, view.width), to_photo(y - h / 2, view.top, view.height),
                          to_photo(x + w / 2, view.left, view.width), to_photo(y + h / 2, view.top, view.height)},
                         score, kind});
      }
  }
  return found;
}

inline double shared_area(const Box& a, const Box& b) {
  return Box{std::max(a.left, b.left), std::max(a.top, b.top), std::min(a.right, b.right), std::min(a.bottom, b.bottom)}.area();
}

// Intersection over union: 1 for the same box, 0 for boxes that don't touch.
inline double overlap(const Box& a, const Box& b) {
  const double shared = shared_area(a, b), all = a.area() + b.area() - shared;
  return all > 0 ? shared / all : 0;
}

// Non-maximum suppression: the best box stays, and removes the ones that overlap it too much.
inline std::vector<Found> remove_doubles(std::vector<Found> found, double max_overlap = 0.45) {
  std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.score > b.score; });
  std::vector<Found> kept;
  for (const Found& f : found)
    if (std::none_of(kept.begin(), kept.end(), [&](const Found& k) { return overlap(k.box, f.box) > max_overlap; }))
      kept.push_back(f);
  return kept;
}
