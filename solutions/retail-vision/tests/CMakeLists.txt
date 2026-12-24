cmake_minimum_required(VERSION 3.10)
project(retail-vision-host-tests LANGUAGES CXX)

# Host-only: stub/sscma.h replaces the SDK, so no camera or toolchain is needed.
# yolo-detector carries its own copy of the tracker and runs the same test.
#
#   cmake -S tests -B tests/build && cmake --build tests/build && ctest --test-dir tests/build

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()

function(add_tracker_test solution namespace)
    set(main ${CMAKE_CURRENT_LIST_DIR}/../../${solution}/main)
    set(name ${namespace}_tracker_velocity_test)
    add_executable(${name} ${CMAKE_CURRENT_LIST_DIR}/tracker_velocity_test.cpp ${main}/person_tracker.cpp)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/stub ${main})
    target_compile_definitions(${name} PRIVATE TRACKER_NAMESPACE=${namespace})
    add_test(NAME ${name} COMMAND ${name})
endfunction()

add_tracker_test(retail-vision retail_vision)
add_tracker_test(yolo-detector yolo)

# The fixtures and tracker_fixture_test.cpp come from
# https://github.com/Seeed-Solution/retail-vision, whose trackers run the same files.
file(GLOB fixtures ${CMAKE_CURRENT_LIST_DIR}/fixtures/*.json)
add_executable(tracker_fixture_test ${CMAKE_CURRENT_LIST_DIR}/tracker_fixture_test.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../main/person_tracker.cpp)
target_include_directories(tracker_fixture_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/stub
    ${CMAKE_CURRENT_LIST_DIR}/../main ${CMAKE_CURRENT_LIST_DIR}/../../../components/json)
add_test(NAME tracker_fixtures COMMAND tracker_fixture_test ${fixtures})
