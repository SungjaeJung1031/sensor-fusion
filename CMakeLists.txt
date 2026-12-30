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

# Simulated data only: the tests don't need nuScenes.
add_program(range_filter_test tests/range_filter_test.cpp)
add_test(NAME range_filter COMMAND range_filter_test)

add_program(radar_tracker apps/radar_tracker.cpp)
add_program(car_tracker_test tests/car_tracker_test.cpp)
add_test(NAME car_tracker COMMAND car_tracker_test)

add_program(five_radars apps/five_radars.cpp)

add_program(many_cars apps/many_cars.cpp)
add_program(multi_tracker_test tests/multi_tracker_test.cpp)
add_test(NAME multi_tracker COMMAND multi_tracker_test)
