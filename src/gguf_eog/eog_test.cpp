// Regression test for GAP_ANALYSIS N1: automatic GGUF EOG stop-token detection.
//
// usage: eog_test <model.gguf> <ovfe|legacy|artifact.json> <device|backend> [KEY=VALUE ...]
//   EXPECT_STOP=id1,id2   assert these IDs are present in default stop_token_ids
//   FORBID_STOP=id1,id2   assert these IDs are absent from default stop_token_ids
//   PROMPT=<raw_prompt>   run greedy generation and assert it stops early at an EXPECT_STOP token
//   MAX_TOKENS=48         max_new_tokens for PROMPT check (default 48)
//   PAGED=1               use ContinuousBatching / Paged mode for artifact.json
//   CHECK_OVERRIDE=42     verify explicit stop_token_ids are not overwritten by detected EOG IDs

#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "openvino/genai/gguf.hpp"
#include "openvino/genai/llm_pipeline.hpp"
#include "openvino/runtime/core.hpp"

namespace {

std::set<int64_t> parse_id_list(const std::string& s) {
    std::set<int64_t> ids;
    std::stringstream ss(s);
    for (std::string item; std::getline(ss, item, ',');) {
        if (!item.empty()) {
            ids.insert(std::stoll(item));
        }
    }
    return ids;
}

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_pass;
        std::cout << "[PASS] " << msg << "\n";
    } else {
        ++g_fail;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

std::string format_set(const std::set<int64_t>& s) {
    std::ostringstream oss;
    oss << "{";
    bool first = true;
    for (int64_t v : s) {
        if (!first) oss << ", ";
        oss << v;
        first = false;
    }
    oss << "}";
    return oss.str();
}

}  // namespace

int main(int argc, char* argv[]) try {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0]
                  << " <model.gguf> <ovfe|legacy|artifact.json> <device|backend> [KEY=VALUE ...]\n";
        return 1;
    }

    const std::string gguf = argv[1];
    const std::string mode = argv[2];
    const std::string device = argv[3];

    std::set<int64_t> expect_stop;
    std::set<int64_t> forbid_stop;
    std::string prompt;
    size_t max_tokens = 48;
    bool paged = false;
    int64_t override_id = -1;

    for (int i = 4; i < argc; ++i) {
        const std::string kv = argv[i];
        const auto eq = kv.find('=');
        if (eq == std::string::npos) {
            throw std::invalid_argument("expected KEY=VALUE, got: " + kv);
        }
        const std::string k = kv.substr(0, eq);
        const std::string v = kv.substr(eq + 1);
        if (k == "EXPECT_STOP") {
            expect_stop = parse_id_list(v);
        } else if (k == "FORBID_STOP") {
            forbid_stop = parse_id_list(v);
        } else if (k == "PROMPT") {
            prompt = v;
        } else if (k == "MAX_TOKENS") {
            max_tokens = std::stoul(v);
        } else if (k == "PAGED") {
            paged = (v == "1" || v == "YES" || v == "true");
        } else if (k == "CHECK_OVERRIDE") {
            override_id = std::stoll(v);
        } else {
            throw std::invalid_argument("unknown option: " + k);
        }
    }

    ov::Core core;
    ov::CompiledModel compiled;
    std::unique_ptr<ov::genai::LLMPipeline> pipe;

    const bool is_artifact = (mode != "ovfe" && mode != "legacy");
    if (!is_artifact) {
        ov::AnyMap props{{"ATTENTION_BACKEND", "SDPA"},
                         {ov::genai::gguf_reader.name(), std::string(mode == "ovfe" ? "FRONTEND" : "LEGACY")}};
        pipe = std::make_unique<ov::genai::LLMPipeline>(gguf, device, props);
    } else {
        ov::AnyMap props{{"GGML_WEIGHTS", gguf}};
        if (!device.empty() && device != "-") {
            props["GGML_BACKEND"] = device;
        }
        if (paged) {
            props["GGML_PAGED"] = "YES";
        }
        compiled = core.compile_model(mode, "GGML", props);
        ov::genai::Tokenizer tokenizer(gguf);
        if (paged) {
            pipe = std::make_unique<ov::genai::LLMPipeline>(compiled, tokenizer, ov::genai::SchedulerConfig{});
        } else {
            pipe = std::make_unique<ov::genai::LLMPipeline>(compiled.create_infer_request(), tokenizer);
        }
    }

    const auto default_cfg = pipe->get_generation_config();
    std::cout << "default eos_token_id: " << default_cfg.eos_token_id
              << ", stop_token_ids: " << format_set(default_cfg.stop_token_ids) << "\n";

    for (int64_t id : expect_stop) {
        check(default_cfg.stop_token_ids.count(id) > 0,
              "default stop_token_ids contains expected EOG id " + std::to_string(id));
    }
    for (int64_t id : forbid_stop) {
        check(default_cfg.stop_token_ids.count(id) == 0,
              "default stop_token_ids excludes forbidden id " + std::to_string(id));
    }

    if (override_id >= 0 && is_artifact) {
        ov::genai::GenerationConfig custom_cfg;
        custom_cfg.eos_token_id = override_id;
        custom_cfg.stop_token_ids = {override_id};
        ov::genai::Tokenizer tokenizer(gguf);
        std::unique_ptr<ov::genai::LLMPipeline> custom_pipe;
        if (paged) {
            custom_pipe = std::make_unique<ov::genai::LLMPipeline>(
                compiled, tokenizer, ov::genai::SchedulerConfig{}, custom_cfg);
        } else {
            custom_pipe = std::make_unique<ov::genai::LLMPipeline>(
                compiled.create_infer_request(), tokenizer, custom_cfg);
        }
        const auto got = custom_pipe->get_generation_config().stop_token_ids;
        check(got == std::set<int64_t>{override_id},
              "explicit stop_token_ids preserved without EOG injection (got " + format_set(got) + ")");
    }

    if (!prompt.empty()) {
        auto tok = pipe->get_tokenizer();
        const auto inputs = tok.encode(prompt);
        auto cfg = pipe->get_generation_config();
        cfg.max_new_tokens = max_tokens;
        cfg.apply_chat_template = false;
        cfg.do_sample = false;
        cfg.ignore_eos = false;

        const auto res = pipe->generate(inputs, cfg);
        const auto& gen_ids = res.tokens.empty() ? std::vector<int64_t>{} : res.tokens[0];
        std::cout << "generated " << gen_ids.size() << " tokens, text: " << tok.decode(gen_ids) << "\n";

        check(!gen_ids.empty() && gen_ids.size() < max_tokens,
              "generation stopped early before max_new_tokens (" + std::to_string(gen_ids.size()) +
                  " < " + std::to_string(max_tokens) + ")");
        if (!gen_ids.empty() && !expect_stop.empty()) {
            const int64_t last_id = gen_ids.back();
            check(expect_stop.count(last_id) > 0,
                  "last generated token (" + std::to_string(last_id) + ") is in EXPECT_STOP");
        }
    }

    std::cout << "summary: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 2;
}
