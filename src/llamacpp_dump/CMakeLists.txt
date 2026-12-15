cmake_minimum_required(VERSION 3.23)
project(llamacpp_dump CXX)

# llama-config.cmake in the llama.cpp build-cli dir is broken for out-of-tree consumers
# (stale LLAMA_INCLUDE_DIR), so link manually: llama.lib + llama.h + ggml.h.
set(LLAMA_CPP_DIR "H:/Dev/ggml_review/llama.cpp" CACHE PATH "llama.cpp source tree")
set(LLAMA_CPP_BUILD "H:/Dev/ggml_review/llama.cpp/build-cli" CACHE PATH "llama.cpp build dir")

add_executable(dump_llamacpp dump_llamacpp.cpp)
target_include_directories(dump_llamacpp PRIVATE
    ${LLAMA_CPP_DIR}/include
    ${LLAMA_CPP_DIR}/ggml/include)
target_link_libraries(dump_llamacpp PRIVATE ${LLAMA_CPP_BUILD}/src/Release/llama.lib)
target_compile_features(dump_llamacpp PRIVATE cxx_std_17)
