cmake_minimum_required(VERSION 3.23)
project(ggml_requests CXX)

# -DOpenVINO_DIR=<openvino build> [-DOpenVINOGenAI_DIR=<genai build>]
find_package(OpenVINO REQUIRED COMPONENTS Runtime)
find_package(OpenVINOGenAI QUIET)

add_executable(requests_test requests_test.cpp)
target_link_libraries(requests_test PRIVATE openvino::runtime)
target_compile_features(requests_test PRIVATE cxx_std_17)

add_executable(perf_ggml perf_ggml.cpp)
target_link_libraries(perf_ggml PRIVATE openvino::runtime)
target_compile_features(perf_ggml PRIVATE cxx_std_17)

add_executable(dump_ggml dump_ggml.cpp)
target_link_libraries(dump_ggml PRIVATE openvino::runtime)
target_compile_features(dump_ggml PRIVATE cxx_std_17)

if (OpenVINOGenAI_FOUND)
    add_executable(perf_genai perf_genai.cpp)
    target_link_libraries(perf_genai PRIVATE openvino::genai)
    target_compile_features(perf_genai PRIVATE cxx_std_17)
endif()
