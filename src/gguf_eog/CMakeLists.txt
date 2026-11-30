cmake_minimum_required(VERSION 3.23)
project(gguf_eog CXX)

# -DOpenVINO_DIR=<openvino build> -DOpenVINOGenAI_DIR=<genai build>
find_package(OpenVINOGenAI REQUIRED)

add_executable(eog_test eog_test.cpp)
target_link_libraries(eog_test PRIVATE openvino::genai)
target_compile_features(eog_test PRIVATE cxx_std_17)
