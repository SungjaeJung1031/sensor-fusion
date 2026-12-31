// Checks the code around the network with made-up photos and answers.
#include <cmath>
#include <cstdio>

#include "check.hpp"
#include "fusion/car_detector.hpp"

bool near(double a, double b, double tolerance = 1e-4) { return std::abs(a - b) <= tolerance; }

int main() {
  const Box a{0, 0, 10, 10};
  CHECK(near(overlap(a, a), 1));
  CHECK(near(overlap(a, {5, 0, 15, 10}), 50.0 / 150));
  CHECK(overlap(a, {10, 0, 20, 10}) == 0 && overlap(a, {30, 30, 40, 40}) == 0);

  // Two boxes on one car, one on its neighbor.
  const auto kept = remove_doubles({{{1, 0, 11, 10}, 0.6, kCar}, {a, 0.9, kCar}, {{8, 0, 18, 10}, 0.5, kCar}});
  CHECK(kept.size() == 2 && kept[0].score == 0.9 && kept[1].score == 0.5);

  // A 1600 x 900 photo in a 640 x 640 network: 0.4 network pixels per photo pixel, gray below.
  const int size = 640;
  Photo photo{1600, 900, std::vector<std::uint8_t>(1600 * 900 * 3)};
  for (std::size_t i = 0; i < photo.rgb.size(); i += 3) photo.rgb[i] = 200, photo.rgb[i + 1] = 100, photo.rgb[i + 2] = 50;
  const View whole = fit(0, 0, 1600, 900, size);
  CHECK(near(whole.scale, 0.4));
  const auto input = network_input(photo, whole, size);
  CHECK(input[0] == 50 && input[size * size] == 100 && input[2 * size * size] == 200);  // blue, green, red
  CHECK(input[359 * size] == 50 && input[360 * size] == 114);

  // One answer in the second grid (cells of 16 pixels), row 3, column 5.
  std::vector<float> answers(std::size_t(80 * 80 + 40 * 40 + 20 * 20) * (5 + kKinds));
  float* one = &answers[std::size_t(80 * 80 + 3 * 40 + 5) * (5 + kKinds)];
  one[0] = 0.5f, one[1] = 0.25f, one[2] = std::log(4.0f), one[3] = std::log(2.0f), one[4] = 0.9f, one[5 + kCar] = 0.8f;
  const auto found = read_answers(answers.data(), whole, size, 0.1);
  CHECK(found.size() == 1 && found[0].kind == kCar && near(found[0].score, 0.72));
  CHECK(near(found[0].box.left, (88 - 32) / 0.4) && near(found[0].box.right, (88 + 32) / 0.4));
  CHECK(near(found[0].box.top, (52 - 16) / 0.4) && near(found[0].box.bottom, (52 + 16) / 0.4));

  // The same answer, if the network saw only the right part of the photo.
  const View right = fit(700, 0, 900, 900, size);
  CHECK(near(read_answers(answers.data(), right, size, 0.1)[0].box.left, 700 + 56 / right.scale));

  one[4] = 0.05f;
  CHECK(read_answers(answers.data(), whole, size, 0.1).empty());
  one[4] = 0.9f, one[5 + kCar] = 0, one[5] = 0.8f;  // a person
  CHECK(read_answers(answers.data(), whole, size, 0.1).empty());
  std::puts("OK");
}
