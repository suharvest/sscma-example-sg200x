cmake_minimum_required(VERSION 3.16)
project(vision-edge-host-tests LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED)

if(NOT VB_SOURCE_DIR)
    message(FATAL_ERROR "Pass -DVB_SOURCE_DIR=/path/to/retail-vision (191f0c8d)")
endif()

set(VE_EXPECTED_VB_REV "191f0c8d")
execute_process(
    COMMAND git -C "${VB_SOURCE_DIR}" rev-parse --short=8 HEAD
    OUTPUT_VARIABLE _vb_git_rev ERROR_VARIABLE _vb_rev_err
    RESULT_VARIABLE _vb_rev_rc OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _vb_rev_rc EQUAL 0)
    message(FATAL_ERROR "Failed to read VB_SOURCE_DIR revision (rc=${_vb_rev_rc}): ${_vb_rev_err}")
endif()
if(NOT _vb_git_rev STREQUAL VE_EXPECTED_VB_REV)
    message(FATAL_ERROR "VB_SOURCE_DIR revision mismatch: expected ${VE_EXPECTED_VB_REV}, got '${_vb_git_rev}'")
endif()
execute_process(
    COMMAND git -C "${VB_SOURCE_DIR}" status --porcelain -- core-cpp/vb
    OUTPUT_VARIABLE _vb_dirty ERROR_VARIABLE _vb_dirty_err
    RESULT_VARIABLE _vb_dirty_rc OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _vb_dirty_rc EQUAL 0)
    message(FATAL_ERROR "Failed to verify VB_SOURCE_DIR cleanliness (rc=${_vb_dirty_rc}): ${_vb_dirty_err}")
endif()
if(NOT _vb_dirty STREQUAL "")
    message(FATAL_ERROR "VB_SOURCE_DIR core-cpp/vb is dirty:\n${_vb_dirty}")
endif()

set(VB_TESTS OFF CACHE BOOL "" FORCE)
set(VB_BUILD_C_API OFF CACHE BOOL "" FORCE)
set(VB_WITH_GST OFF CACHE BOOL "" FORCE)
set(VB_WITH_JPEG OFF CACHE BOOL "" FORCE)
set(VB_WITH_TLS OFF CACHE BOOL "" FORCE)
set(VB_BACKENDS "" CACHE STRING "" FORCE)
add_subdirectory("${VB_SOURCE_DIR}/core-cpp/vb" "${CMAKE_BINARY_DIR}/vb_algo_build" EXCLUDE_FROM_ALL)

enable_testing()

add_executable(test_vision_edge
    ${CMAKE_CURRENT_LIST_DIR}/test_vision_edge.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../main/config.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../main/config_io.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../main/vb_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../main/mqtt_profiles.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../main/mqtt_transport.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../main/parking_config.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../main/parking_profiles.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../main/parking_store.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../main/http_preview.cpp
)
target_include_directories(test_vision_edge PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../main
    ${VB_SOURCE_DIR}/core-cpp/vb/include
    ${VB_SOURCE_DIR}/core-cpp/vb/third_party
)
target_compile_options(test_vision_edge PRIVATE -Wall -Wextra)
target_link_libraries(test_vision_edge PRIVATE vb_algo OpenSSL::Crypto Threads::Threads)

find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs)
if(OpenCV_FOUND)
    message(STATUS "vision-edge host tests: enabling OpenCV crop/encode tests")
    target_compile_definitions(test_vision_edge PRIVATE VISION_EDGE_WITH_OPENCV=1)
    target_include_directories(test_vision_edge PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(test_vision_edge PRIVATE ${OpenCV_LIBS})
endif()

add_test(NAME vision_edge_host COMMAND test_vision_edge)
