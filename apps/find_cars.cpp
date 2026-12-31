// Finds cars, trucks and buses in photos with a YOLOX network.
//
//   find_cars MODEL.onnx FOLDER images.csv found.csv [--two-views] [--keep-doubles] [--threads N]
//
// images.csv comes from tools/extract_images.py; its file names are relative to FOLDER.
#include <onnxruntime_cxx_api.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#include "fusion/car_detector.hpp"
#include "stb_image.h"

Photo load(const std::string& path) {
  int width = 0, height = 0, channels = 0;
  stbi_uc* pixels = stbi_load(path.c_str(), &width, &height, &channels, 3);
  if (!pixels) throw std::runtime_error("cannot read " + path);
  Photo photo{width, height, {pixels, pixels + std::size_t(3) * width * height}};
  stbi_image_free(pixels);
  return photo;
}

class Network {
 public:
  Network(const char* path, int threads) : session_(env_, path, options(threads)) {
    size_ = int(session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape()[2]);
  }
  int size() const { return size_; }

  std::vector<Found> look(const Photo& photo, const View& view, double min_score) {
    std::vector<float> input = network_input(photo, view, size_);
    const std::int64_t shape[] = {1, 3, size_, size_};
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const Ort::Value tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(), shape, 4);
    const char *in = "images", *out = "output";
    const auto start = std::chrono::steady_clock::now();
    const auto answers = session_.Run(Ort::RunOptions{nullptr}, &in, &tensor, 1, &out, 1);
    seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    ++runs;
    return read_answers(answers[0].GetTensorData<float>(), view, size_, min_score);
  }

  double seconds = 0;  // spent in the network
  int runs = 0;

 private:
  static Ort::SessionOptions options(int threads) {
    Ort::SessionOptions o;
    o.SetIntraOpNumThreads(threads);
    return o;
  }
  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING};
  Ort::Session session_;
  int size_ = 0;
};

int main(int argc, char** argv) {
  if (argc < 5) return std::fprintf(stderr, "usage: find_cars MODEL.onnx FOLDER images.csv found.csv [--two-views] [--keep-doubles] [--threads N]\n"), 2;
  bool two_views = false, keep_doubles = false;
  int threads = 1;
  for (int i = 5; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--two-views")) two_views = true;
    if (!std::strcmp(argv[i], "--keep-doubles")) keep_doubles = true;
    if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
  }
  try {
    Network network(argv[1], threads);
    std::ifstream list(argv[3]);
    std::ofstream out(argv[4]);
    if (!list || !out) throw std::runtime_error("cannot open the list or the result file");
    out << "image,left,top,right,bottom,score,kind\n";
    std::string line;
    std::getline(list, line);  // the names of the columns
    while (std::getline(list, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      const std::string number = line.substr(0, line.find(',')), file = line.substr(line.rfind(',') + 1);
      const Photo photo = load(std::string(argv[2]) + "/" + file);

      std::vector<Found> found;
      if (two_views) {  // the left and the right part, as squares that overlap in the middle
        const int side = photo.height;
        for (int left : {0, photo.width - side})
          for (const Found& f : network.look(photo, fit(left, 0, side, side, network.size()), 0.05)) found.push_back(f);
      } else {
        found = network.look(photo, fit(0, 0, photo.width, photo.height, network.size()), 0.05);
      }
      if (!keep_doubles) found = remove_doubles(std::move(found));
      for (const Found& f : found)
        out << number << ',' << f.box.left << ',' << f.box.top << ',' << f.box.right << ',' << f.box.bottom << ',' << f.score << ','
            << f.kind << '\n';
    }
    std::printf("%d runs of the network, %.0f ms each with %d thread(s)\n", network.runs, 1e3 * network.seconds / network.runs, threads);
  } catch (const std::exception& error) {
    return std::fprintf(stderr, "%s\n", error.what()), 1;
  }
}
