# sensor-fusion

Kalman filters, tracking and camera detection in C++20, tried on real automotive data. Companion code for
the [Scientific Computing](https://sungjaejung1031.github.io/blog/scientific-computing/) posts.

| Part | Code | Post |
|---|---|---|
| Reading the data | [`radar_file.hpp`](include/fusion/radar_file.hpp), [`frames.hpp`](include/fusion/frames.hpp), [`check_frames.py`](tools/check_frames.py) | [Reading a driving dataset](https://sungjaejung1031.github.io/blog/scientific-computing/reading-nuscenes) |
| 1. One car, one dimension | [`range_filter.hpp`](include/fusion/range_filter.hpp), [`lead_car.cpp`](apps/lead_car.cpp) | [The Kalman filter on real radar data](https://sungjaejung1031.github.io/blog/scientific-computing/kalman-filter-1d) |
| 2. One car on the ground, one moving radar | [`car_tracker.hpp`](include/fusion/car_tracker.hpp), [`radar_tracker.cpp`](apps/radar_tracker.cpp) | [Tracking a car with one radar](https://sungjaejung1031.github.io/blog/scientific-computing/kalman-filter-radar) |
| 3. One car, five radars | [`car_tracker.hpp`](include/fusion/car_tracker.hpp), [`five_radars.cpp`](apps/five_radars.cpp) | [Combining five radars](https://sungjaejung1031.github.io/blog/scientific-computing/kalman-filter-five-radars) |
| 4. Many cars | [`multi_tracker.hpp`](include/fusion/multi_tracker.hpp), [`assignment.hpp`](include/fusion/assignment.hpp), [`many_cars.cpp`](apps/many_cars.cpp) | [Tracking many cars at once](https://sungjaejung1031.github.io/blog/scientific-computing/kalman-filter-many-cars) |
| 5. Cars in photos | [`car_detector.hpp`](include/fusion/car_detector.hpp), [`find_cars.cpp`](apps/find_cars.cpp), [`judge_cars.cpp`](apps/judge_cars.cpp) | [Finding cars in camera images](https://sungjaejung1031.github.io/blog/scientific-computing/finding-cars-in-images) |
| 6. Radar and cameras | [`multi_tracker.hpp`](include/fusion/multi_tracker.hpp), [`fuse_camera.cpp`](apps/fuse_camera.cpp) | [Radar and cameras in one Kalman filter](https://sungjaejung1031.github.io/blog/scientific-computing/radar-camera-fusion) |
| 7. Better camera distances | [`car_distance.hpp`](include/fusion/car_distance.hpp), [`better_distance.cpp`](apps/better_distance.cpp), [`flow_boxes.py`](tools/flow_boxes.py), [`two_cameras.py`](tools/two_cameras.py) | [Can better camera distances improve radar and camera fusion?](https://sungjaejung1031.github.io/blog/scientific-computing/better-camera-distances) |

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

The first post checks the coordinate changes against the dataset's own numbers:

```sh
python3 tools/check_frames.py /path/to/nuscenes
python3 tools/coordinates_view.py /path/to/nuscenes data/coordinates.json
```

## Find cars in the photos

`find_cars` needs a release of [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) (tried with 1.20.1), and
`yolox_s.onnx` or `yolox_tiny.onnx` from the [YOLOX releases](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0).
CMake downloads [stb_image](https://github.com/nothings/stb) to read the photos.

```sh
cmake -S . -B build -DONNXRUNTIME_DIR=/path/to/onnxruntime
cmake --build build
python3 tools/extract_images.py /path/to/nuscenes data
build/find_cars yolox_s.onnx /path/to/nuscenes data/images.csv data/found.csv   # --two-views for the left and right half
build/judge_cars data/images.csv data/image_boxes.csv data/found.csv --list data/cars.csv
python3 tools/camera_fills_gaps.py /path/to/nuscenes data 0.39 scene-1077 data/many_trace.csv   # compared with the radars
```

## Combine radar and cameras

This needs the cars in all photos, not only in the annotated ones. List the other photos in the same form, for example:

```sh
(echo image,file; cd /path/to/nuscenes; find sweeps/CAM_* -name "*.jpg" | sort | awk '{print NR-1","$0}') > data/sweeps.csv
build/find_cars yolox_s.onnx /path/to/nuscenes data/sweeps.csv data/found_sweeps.csv
python3 tools/extract_sightings.py /path/to/nuscenes data/scenes data/images.csv data/found.csv data/sweeps.csv data/found_sweeps.csv
build/fuse_camera data/scenes scene-1077 --trace data/fused_trace.csv
python3 tools/fused_view.py /path/to/nuscenes data scene-1077 data/film   # needs Pillow and ffmpeg
```

## Better camera distances

```sh
python3 tools/flow_boxes.py /path/to/nuscenes data/flow.csv data/images.csv data/found.csv data/sweeps.csv data/found_sweeps.csv   # OpenCV
python3 tools/extract_cues.py /path/to/nuscenes data/scenes data/flow.csv
build/better_distance data/scenes scene-0796 scene-0916 scene-1077 scene-1094 scene-1100 --cues data/cues.csv
python3 tools/judge_distances.py /path/to/nuscenes data     # needs the cues of all ten scenes
python3 tools/two_cameras.py /path/to/nuscenes              # OpenCV
python3 tools/distances_view.py /path/to/nuscenes data scene-0796 CAM_BACK data/film
```

## License

The code is under the [MIT License](LICENSE). The nuScenes data is not: it's licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) with
[additional terms](https://www.nuscenes.org/terms-of-use), for non-commercial use, and that covers the
CSV files, pictures and drawings the tools make from it. YOLOX, ONNX Runtime and stb_image have their own
licenses and aren't part of this repository.

> H. Caesar et al., "nuScenes: A multimodal dataset for autonomous driving", CVPR 2020.

This project isn't affiliated with or endorsed by the nuScenes authors.
