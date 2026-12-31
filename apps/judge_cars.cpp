// Compares the cars found in the photos with the annotated ones.
//
//   judge_cars images.csv image_boxes.csv found.csv [--overlap 0.3] [--list cars.csv]
//
// --list writes the best score for every annotated car that counts, 0 if it wasn't found.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>

#include "fusion/car_detector.hpp"

using Row = std::vector<std::string>;

std::vector<Row> read_csv(const char* path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error(std::string("cannot open ") + path);
  std::vector<Row> rows;
  std::string line, cell;
  std::getline(file, line);  // the names of the columns
  while (std::getline(file, line)) {
    std::istringstream cells(line);
    rows.emplace_back();
    while (std::getline(cells, cell, ',')) rows.back().push_back(cell);
  }
  return rows;
}

struct Car {
  Box box;
  bool counts;
  double distance;
  std::string object;
  double score = 0;  // of the box that found it; 0 if none did
};

struct Image {
  std::string scene;
  std::vector<Car> cars;
  std::vector<Found> found;
};

struct Verdict {
  double score;
  bool right;
};

// Best box first, each takes the annotated car it overlaps most. Boxes on cars that don't count are
// neither right nor wrong.
void judge(Image& image, double min_overlap, std::vector<Verdict>& verdicts) {
  for (const Found& f : image.found) {
    Car* best = nullptr;
    bool ignore = f.box.bottom - f.box.top < 25;
    for (Car& car : image.cars) {
      const double o = overlap(f.box, car.box);
      if (!car.counts) ignore = ignore || o >= 0.3 || shared_area(f.box, car.box) > 0.5 * f.box.area();
      if (car.counts && car.score == 0 && o >= min_overlap && (!best || o > overlap(f.box, best->box))) best = &car;
    }
    if (best) best->score = f.score;
    if (best || !ignore) verdicts.push_back({f.score, best != nullptr});
  }
}

struct Result {
  double precision, recall;
  int right, wrong, cars;
};

Result at(const std::vector<Verdict>& verdicts, int cars, double min_score) {
  int right = 0, wrong = 0;
  for (const Verdict& v : verdicts)
    if (v.score >= min_score) ++(v.right ? right : wrong);
  return {right + wrong ? double(right) / (right + wrong) : 1, double(right) / cars, right, wrong, cars};
}

// Average precision: the area under the curve of precision over recall.
double average_precision(std::vector<Verdict> v, int cars) {
  std::sort(v.begin(), v.end(), [](const Verdict& a, const Verdict& b) { return a.score > b.score; });
  std::vector<double> precision;
  int right = 0;
  for (std::size_t i = 0; i < v.size(); ++i) precision.push_back(double(right += v[i].right) / double(i + 1));
  double best = 0, area = 0;
  for (std::size_t i = v.size(); i-- > 0;) {
    best = std::max(best, precision[i]);
    if (v[i].right) area += best / cars;
  }
  return area;
}

int main(int argc, char** argv) {
  if (argc < 4) return std::fprintf(stderr, "usage: judge_cars images.csv image_boxes.csv found.csv [--overlap 0.3] [--list cars.csv]\n"), 2;
  double min_overlap = 0.3;
  const char* list = nullptr;
  for (int i = 4; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--overlap")) min_overlap = std::atof(argv[i + 1]);
    if (!std::strcmp(argv[i], "--list")) list = argv[i + 1];
  }
  try {
    std::vector<Image> images;
    for (const Row& r : read_csv(argv[1])) images.push_back({r.at(1), {}, {}});
    auto box = [](const Row& r, std::size_t i) { return Box{std::stod(r.at(i)), std::stod(r.at(i + 1)), std::stod(r.at(i + 2)), std::stod(r.at(i + 3))}; };
    for (const Row& r : read_csv(argv[2])) images.at(std::stoul(r[0])).cars.push_back({box(r, 2), r[1] == "1", std::stod(r.at(6)), r.at(7)});
    for (const Row& r : read_csv(argv[3])) images.at(std::stoul(r[0])).found.push_back({box(r, 1), std::stod(r.at(5)), std::stoi(r.at(6))});

    const std::array tuning{"scene-0061", "scene-0103", "scene-0553", "scene-0655", "scene-0757"};
    const std::array night{"scene-1077", "scene-1094", "scene-1100"};
    auto in = [](const auto& names, const Image& i) { return std::find(names.begin(), names.end(), i.scene) != names.end(); };
    struct Part {
      const char* name;
      std::function<bool(const Image&)> has;
      std::vector<Verdict> verdicts = {};
      int cars = 0;
    };
    std::array parts{Part{"tuning scenes", [&](const Image& i) { return in(tuning, i); }},
                     Part{"new scenes", [&](const Image& i) { return !in(tuning, i); }},
                     Part{"new, by day", [&](const Image& i) { return !in(tuning, i) && !in(night, i); }},
                     Part{"new, at night", [&](const Image& i) { return in(night, i); }}};
    for (Image& image : images) {
      std::vector<Verdict> verdicts;
      judge(image, min_overlap, verdicts);
      for (Part& part : parts)
        if (part.has(image)) {
          part.verdicts.insert(part.verdicts.end(), verdicts.begin(), verdicts.end());
          part.cars += int(std::count_if(image.cars.begin(), image.cars.end(), [](const Car& c) { return c.counts; }));
        }
    }

    if (list) {
      std::ofstream out(list);
      out << "image,object,score\n";
      for (std::size_t i = 0; i < images.size(); ++i)
        for (const Car& c : images[i].cars)
          if (c.counts) out << i << ',' << c.object << ',' << c.score << '\n';
    }

    // The minimum score is chosen on the tuning scenes: where precision and recall are best together.
    double chosen = 0, best = 0;
    for (double s = 0.05; s < 0.9; s += 0.01) {
      const Result r = at(parts[0].verdicts, parts[0].cars, s);
      const double both = 2 * r.precision * r.recall / (r.precision + r.recall);
      if (both > best) best = both, chosen = s;
    }
    std::printf("overlap at least %.2f, score at least %.2f\n", min_overlap, chosen);
    std::printf("%-15s %6s %6s %6s %10s %7s %6s\n", "", "cars", "right", "wrong", "precision", "recall", "AP");
    for (const Part& part : parts) {
      const Result r = at(part.verdicts, part.cars, chosen);
      std::printf("%-15s %6d %6d %6d %9.1f%% %6.1f%% %6.3f\n", part.name, r.cars, r.right, r.wrong, 100 * r.precision, 100 * r.recall,
                  average_precision(part.verdicts, part.cars));
    }
    std::printf("\nnew scenes, by minimum score: precision, recall\n");
    for (double s : {0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}) {
      const Result r = at(parts[1].verdicts, parts[1].cars, s);
      std::printf("%.2f  %5.1f%%  %5.1f%%\n", s, 100 * r.precision, 100 * r.recall);
    }
    std::printf("\nnew scenes, by distance: found\n");
    const std::array edges{0.0, 10.0, 20.0, 30.0, 40.0, 60.0, 1000.0};
    for (std::size_t k = 0; k + 1 < edges.size(); ++k) {
      int cars = 0, found = 0;
      for (const Image& image : images)
        if (parts[1].has(image))
          for (const Car& c : image.cars)
            if (c.counts && c.distance >= edges[k] && c.distance < edges[k + 1]) ++cars, found += c.score >= chosen;
      std::printf("%4.0f m and more  %4d of %4d  %5.1f%%\n", edges[k], found, cars, 100.0 * found / cars);
    }
  } catch (const std::exception& error) {
    return std::fprintf(stderr, "%s\n", error.what()), 1;
  }
}
