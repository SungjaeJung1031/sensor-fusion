# sensor-fusion

Kalman filters and tracking in plain C++20, tried on real automotive radar data. Companion code for
the [Scientific Computing](https://sungjaejung1031.github.io/blog/scientific-computing/) posts.

| Part | Code | Post |
|---|---|---|
| 1. One car, one dimension | [`range_filter.hpp`](include/fusion/range_filter.hpp), [`lead_car.cpp`](apps/lead_car.cpp) | [The Kalman filter on real radar data](https://sungjaejung1031.github.io/blog/scientific-computing/kalman-filter-1d) |
| 2. One car on the ground, one moving radar | [`car_tracker.hpp`](include/fusion/car_tracker.hpp), [`radar_tracker.cpp`](apps/radar_tracker.cpp) | [Tracking a car with one radar](https://sungjaejung1031.github.io/blog/scientific-computing/kalman-filter-radar) |
| 3. One car, five radars | [`car_tracker.hpp`](include/fusion/car_tracker.hpp), [`five_radars.cpp`](apps/five_radars.cpp) | [Combining five radars](https://sungjaejung1031.github.io/blog/scientific-computing/kalman-filter-five-radars) |
| 4. Many cars | [`multi_tracker.hpp`](include/fusion/multi_tracker.hpp), [`assignment.hpp`](include/fusion/assignment.hpp), [`many_cars.cpp`](apps/many_cars.cpp) | [Tracking many cars at once](https://sungjaejung1031.github.io/blog/scientific-computing/kalman-filter-many-cars) |

## Build and test

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

The tests use simulated drives, so they need no data.

## Run it on nuScenes

The dataset isn't included. Create an account on [nuscenes.org](https://www.nuscenes.org/download),
accept the terms, download **Mini (v1.0-mini)** and unpack it. Then:

```sh
python3 tools/extract_lead_car.py /path/to/nuscenes data/lead_car.csv   # needs numpy
build/lead_car data/lead_car.csv data/trace.csv
python3 tools/birds_eye_view.py /path/to/nuscenes data/trace.csv data/   # SVG files and animation data

python3 tools/extract_tracking.py /path/to/nuscenes data/tracking.csv
build/radar_tracker data/tracking.csv data/tracking_trace.csv
python3 tools/tracking_view.py data/tracking.csv data/tracking_trace.csv data/track.json

python3 tools/extract_passing_car.py /path/to/nuscenes data/passing_car.csv
build/five_radars data/passing_car.csv data/passing_trace.csv
python3 tools/passing_view.py data/passing_car.csv data/passing_trace.csv data/passing.json

python3 tools/extract_scene.py /path/to/nuscenes data/scenes
build/many_cars data/scenes scene-0796 scene-0916 scene-1077 scene-1094 scene-1100   # the five new scenes
build/many_cars data/scenes scene-1077 --trace data/many_trace.csv
python3 tools/why_missed.py data/scenes scene-1077 data/many_trace.csv
python3 tools/many_view.py data/scenes scene-1077 data/many_trace.csv data/many.json
```

## License

The code is under the [MIT License](LICENSE). The nuScenes data is not: it's licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) with
[additional terms](https://www.nuscenes.org/terms-of-use), for non-commercial use, and that covers the
CSV files and drawings the tools make from it.

> H. Caesar et al., "nuScenes: A multimodal dataset for autonomous driving", CVPR 2020.

This project isn't affiliated with or endorsed by the nuScenes authors.
