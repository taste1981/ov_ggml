// Raw perf driver for the GGML device built from the GGUF frontend (no GenAI): prefill a fixed
// token-id prompt in one infer() (the runner chunks it internally) and decode GEN tokens greedily,
// timing each phase, for a warmup + N measured runs on fresh infer requests.
//
// usage: perf_ggml <model.gguf> <prompt_ids> <gen> [KEY=VALUE...]
//   properties: GGML_BACKEND (CPU|Vulkan0), GGML_CONTEXT_SIZE, GGML_PREFILL_BUCKETS ("1024" or
//   "1024,512,..."), PERF_RUNS (default 5), PERF_WARMUP (default 1), GGML_PAGED
//
// Output per run: "run <i>: prefill <ms> decode <ms> (<ms>/tok)"; then the medians:
// "TTFT <ms> TPOT <ms/tok>  prompt <n> tokens, gen <g>".

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "openvino/runtime/core.hpp"

namespace {
using Clock = std::chrono::steady_clock;

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// One prefill (tokens) or decode (one token) step on the request.
std::vector<float> step(ov::InferRequest& req, const std::vector<int64_t>& tokens, size_t seq_len) {
    req.set_tensor("input_ids", ov::Tensor(ov::element::i64, {1, tokens.size()}, tokens.data()));
    std::vector<int64_t> mask(seq_len, 1);
    req.set_tensor("attention_mask", ov::Tensor(ov::element::i64, {1, seq_len}, mask.data()));
    std::vector<int32_t> beam{0};
    req.set_tensor("beam_idx", ov::Tensor(ov::element::i32, {1}, beam.data()));
    req.infer();
    const auto out = req.get_output_tensor();
    const size_t vocab = out.get_shape()[2];
    const float* logits = static_cast<const float*>(out.data());
    return std::vector<float>(logits, logits + vocab);
}

size_t argmax(const std::vector<float>& v) {
    return static_cast<size_t>(std::max_element(v.begin(), v.end()) - v.begin());
}
}  // namespace

int main(int argc, char* argv[]) try {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0] << " <model.gguf> <prompt_ids> <gen> [KEY=VALUE...]\n";
        return 1;
    }
    std::ifstream f(argv[2]);
    std::vector<int64_t> ids;
    for (int64_t id; f >> id;) {
        ids.push_back(id);
    }
    if (ids.empty()) {
        std::cerr << "no ids in " << argv[2] << "\n";
        return 1;
    }
    const int gen = std::stoi(argv[3]);
    size_t runs = 5, warmup = 1;
    ov::AnyMap properties;
    for (int i = 4; i < argc; ++i) {
        const std::string kv = argv[i];
        const std::string key = kv.substr(0, kv.find('='));
        const std::string value = kv.substr(kv.find('=') + 1);
        if (key == "PERF_RUNS") {
            runs = std::stoul(value);
            continue;
        }
        if (key == "PERF_WARMUP") {
            warmup = std::stoul(value);
            continue;
        }
        properties[key] = value;
    }

    ov::Core core;
    auto compiled = core.compile_model(argv[1], "GGML", properties);
    std::cout << "GGML_KV_CAPACITY " << compiled.get_property("GGML_KV_CAPACITY").as<uint64_t>() << std::endl;

    std::vector<double> prefill_ms, tpot_ms;
    for (size_t run = 0; run < warmup + runs; ++run) {
        auto req = compiled.create_infer_request();
        const auto t0 = Clock::now();
        auto logits = step(req, ids, ids.size());
        const auto t1 = Clock::now();
        std::vector<size_t> next(gen);
        size_t cur = argmax(logits);
        for (int g = 0; g < gen; ++g) {
            logits = step(req, {static_cast<int64_t>(cur)}, ids.size() + g + 1);
            cur = argmax(logits);
            next[g] = cur;
        }
        const auto t2 = Clock::now();
        const double prefill = ms(t0, t1), decode = ms(t1, t2);
        if (run >= warmup) {
            prefill_ms.push_back(prefill);
            tpot_ms.push_back(decode / gen);
        }
        std::cout << "run " << run << ": prefill " << prefill << " ms, decode " << decode << " ms ("
                  << decode / gen << " ms/tok), greedy";
        for (size_t g : next) {
            std::cout << " " << g;
        }
        std::cout << std::endl;
    }
    std::sort(prefill_ms.begin(), prefill_ms.end());
    std::sort(tpot_ms.begin(), tpot_ms.end());
    const double ttft = prefill_ms[prefill_ms.size() / 2];
    const double tpot = tpot_ms[tpot_ms.size() / 2];
    std::cout << "TTFT " << ttft << " ms  TPOT " << tpot << " ms/tok  prompt " << ids.size()
              << " tokens, gen " << gen << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
}
