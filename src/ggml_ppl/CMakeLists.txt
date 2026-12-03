cmake_minimum_required(VERSION 3.23)
project(ggml_ppl CXX)

# -DOpenVINO_DIR=<openvino build> -DOpenVINOGenAI_DIR=<genai build>
find_package(OpenVINOGenAI REQUIRED)

add_executable(ppl_test ppl_test.cpp)
target_link_libraries(ppl_test PRIVATE openvino::genai)
target_compile_features(ppl_test PRIVATE cxx_std_17)
