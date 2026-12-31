cmake_minimum_required(VERSION 3.20)
project(sensor_fusion LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
enable_testing()

function(add_program name source)
  add_executable(${name} ${source})
  target_include_directories(${name} PRIVATE include)
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic)
endfunction()

add_program(lead_car apps/lead_car.cpp)
add_program(read_radar apps/read_radar.cpp)

# Simulated data only: the tests don't need nuScenes.
add_program(range_filter_test tests/range_filter_test.cpp)
add_test(NAME range_filter COMMAND range_filter_test)

add_program(radar_file_test tests/radar_file_test.cpp)
add_test(NAME radar_file COMMAND radar_file_test)

add_program(radar_tracker apps/radar_tracker.cpp)
add_program(car_tracker_test tests/car_tracker_test.cpp)
add_test(NAME car_tracker COMMAND car_tracker_test)

add_program(five_radars apps/five_radars.cpp)

add_program(many_cars apps/many_cars.cpp)
add_program(fuse_camera apps/fuse_camera.cpp)
add_program(better_distance apps/better_distance.cpp)
add_program(multi_tracker_test tests/multi_tracker_test.cpp)
add_test(NAME multi_tracker COMMAND multi_tracker_test)

add_program(judge_cars apps/judge_cars.cpp)
add_program(car_detector_test tests/car_detector_test.cpp)
add_test(NAME car_detector COMMAND car_detector_test)
add_program(car_distance_test tests/car_distance_test.cpp)
add_test(NAME car_distance COMMAND car_distance_test)

# Running the network needs ONNX Runtime: -DONNXRUNTIME_DIR=/path/to/the/unpacked/release
set(ONNXRUNTIME_DIR "" CACHE PATH "Unpacked ONNX Runtime release, to build find_cars")
if(ONNXRUNTIME_DIR)
  include(FetchContent)
  if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
  endif()
  FetchContent_Declare(stb URL
    https://github.com/nothings/stb/archive/f75e8d1cad7d90d72ef7a4661f1b994ef78b4e31.tar.gz)
  FetchContent_MakeAvailable(stb)
  find_library(ONNXRUNTIME_LIBRARY onnxruntime HINTS ${ONNXRUNTIME_DIR}/lib REQUIRED)
  add_program(find_cars apps/find_cars.cpp)
  target_include_directories(find_cars SYSTEM PRIVATE ${ONNXRUNTIME_DIR}/include ${stb_SOURCE_DIR})
  target_link_libraries(find_cars PRIVATE ${ONNXRUNTIME_LIBRARY})
endif()
