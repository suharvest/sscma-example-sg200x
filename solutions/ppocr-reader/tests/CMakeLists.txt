# Host unit tests: cmake -S solutions/ppocr-reader/tests -B build-ppocr-tests
cmake_minimum_required(VERSION 3.10)
project(ppocr_reader_tests CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

enable_testing()
add_executable(test_text_smoother test_text_smoother.cpp ../main/text_smoother.cpp)
target_include_directories(test_text_smoother PRIVATE ../main)
target_compile_options(test_text_smoother PRIVATE -Wall -Wextra)
add_test(NAME text_smoother COMMAND test_text_smoother)
