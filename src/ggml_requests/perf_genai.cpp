// GenAI perf driver for the GGML device built from the GGUF frontend: LLMPipeline(model.gguf,
// "GGML", properties), a warmup generate, then N measured generates on fresh pipelines (fresh KV
// state each), timing via GenAI's own perf metrics (raw inference durations: TTFT = prompt
// inference to the first token, TPOT = per-token decode; no load/sampling overhead).
//
// usage: perf_genai <model.gguf> <prompt_file> <max_new_tokens> [KEY=VALUE...]
//   properties: GGML_BACKEND (CPU|Vulkan0), GGML_CONTEXT_SIZE, GGML_PREFILL_BUCKETS, GGML_PAGED,
//   PERF_RUNS (default 5), PERF_WARMUP (default 1), STOP_IDS=i,j (generation config)
//
// Output per run: "run <i>: prompt <n> tokens, TTFT <ms>, TPOT <ms/tok>, gen <g> tokens";
// then the medians: "MED TTFT <ms> TPOT <ms/tok>".

#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

#include "openvino/genai/llm_pipeline.hpp"

int main(int argc, char* argv[]) try {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0]
                  << " <model.gguf> <prompt_file> <max_new_tokens> [KEY=VALUE...]\n";
        return 1;
    }
    std::ifstream f(argv[2]);
    std::ostringstream prompt;
    prompt << f.rdbuf();
    if (prompt.str().empty()) {
        std::cerr << "no prompt text in " << argv[2] << "\n";
        return 1;
    }
    ov::genai::GenerationConfig config;
    config.max_new_tokens = std::stoul(argv[3]);
    config.do_sample = false;
    size_t runs = 5, warmup = 1;
    ov::AnyMap properties;
    for (int i = 4; i < argc; ++i) {
        const std::string kv = argv[i];
        const auto eq = kv.find('=');
        if (eq == std::string::npos) {
            throw std::invalid_argument("expected KEY=value, got " + kv);
        }
        const std::string key = kv.substr(0, eq), value = kv.substr(eq + 1);
        if (key == "PERF_RUNS") {
            runs = std::stoul(value);
            continue;
        }
        if (key == "PERF_WARMUP") {
            warmup = std::stoul(value);
            continue;
        }
        if (key == "STOP_IDS") {
            std::stringstream ids(value);
            for (std::string id; std::getline(ids, id, ',');) {
                config.stop_token_ids.insert(std::stoll(id));
            }
            continue;
        }
        properties[key] = value;
    }

    std::vector<double> ttft_ms, tpot_ms;
    for (size_t run = 0; run < warmup + runs; ++run) {
        // A fresh pipeline per run: a generate on one pipeline would be a chat continuation.
        auto pipe = std::make_unique<ov::genai::LLMPipeline>(argv[1], "GGML", properties);
        auto result = pipe->generate(prompt.str(), config);
        auto& m = result.perf_metrics;
        const double ttft = m.get_ttft().mean, tpot = m.get_tpot().mean;
        if (run >= warmup) {
            ttft_ms.push_back(ttft);
            tpot_ms.push_back(tpot);
        }
        std::cout << "run " << run << ": prompt " << m.get_num_input_tokens() << " tokens, TTFT "
                  << ttft << " ms, TPOT " << tpot << " ms/tok, gen " << m.get_num_generated_tokens()
                  << " tokens\n";
    }
    std::sort(ttft_ms.begin(), ttft_ms.end());
    std::sort(tpot_ms.begin(), tpot_ms.end());
    std::cout << "MED TTFT " << ttft_ms[ttft_ms.size() / 2] << " ms  TPOT "
              << tpot_ms[tpot_ms.size() / 2] << " ms/tok\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
}
