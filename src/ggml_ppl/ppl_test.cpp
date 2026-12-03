// N8: perplexity of the GGML plugin's decoders, computed the way llama.cpp's llama-perplexity
// does (tools/perplexity/perplexity.cpp: perplexity), so the two compare.
//   - chunks of N_CTX tokens; token 0 of each chunk becomes BOS when the ids start with BOS
//   - only the second half is scored: logits at positions N_CTX/2 .. N_CTX-2 predict the next token
//   - output as llama-perplexity: running PPL per chunk, then "Final estimate: PPL = x +/- y"
//
// Stateful decoder (default): driven directly through InferRequest (the stateful LLMPipeline
// rejects echo, so it can't return the log prob of every prompt token). The decoder returns only
// the last row's logits, so each chunk is one prefill of its first half (through the prefill
// buckets), then one 1-token infer per scored position.
//
// Paged decoder (PAGED=1, GGML_PAGED=YES): each chunk is one request to GenAI's
// ContinuousBatchingPipeline with echo and max_new_tokens 0. GenAI then gathers every prompt row
// (sampled_tokens_indices), the plugin returns their logits, and GenAI returns the log prob of each
// prompt token (ContinuousBatchingImpl::_fill_prompt_log_probs, float). Prefill buckets must be
// dumped with ALL_LOGITS=1 and hold at most 32 rows.
//
// usage: ppl_test <model.gguf> <d1.json> <ids.txt> [N_CTX=512] [N_CHUNKS=all] [PAGED=1]
//                 [GGML_BACKEND=...] [GGML_BUCKETS=64:d64.json] [other GGML_* properties]
//   N_CTX and N_CHUNKS mean llama-perplexity's -c and --chunks; give both tools the same values.
//
// Method (llama.cpp built with its tools: llama-tokenize, llama-perplexity):
//   1. Text: wikitext-2 test set, wikitext-2-raw/wiki.test.raw from
//      https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
//   2. Token ids, the same ones llama-perplexity uses:
//        llama-tokenize -m model.gguf -f wiki.test.raw --ids --log-disable --no-escape > ids.txt
//      --no-escape is required: without it llama-tokenize turns a literal "\n" in the text into a
//      newline, llama-perplexity -f does not, and the two token streams go out of step.
//   3. Reference: llama-perplexity -m model.gguf -f wiki.test.raw -c 512 --chunks 20 --device none
//      (or --device Vulkan1 -ngl 99 for a GPU reference)
//   4. Artifacts with a KV cache larger than N_CTX, so the ring never wraps inside a chunk:
//        dump_cgraph model.gguf d1.json 1024; set N_TOKENS=64; dump_cgraph model.gguf d64.json 1024
//   5. ppl_test model.gguf d1.json ids.txt N_CHUNKS=20 GGML_BACKEND=CPU GGML_BUCKETS=64:d64.json
//      Leaving out GGML_BUCKETS runs every position through d1 (checks the bucket path by A/B).
//   Paged: set N_TOKENS=32 and ALL_LOGITS=1; dump_cgraph model.gguf d32_all.json 1024, then
//      ppl_test model.gguf d1.json ids.txt N_CHUNKS=20 PAGED=1 GGML_BACKEND=CPU GGML_BUCKETS=32:d32_all.json

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "openvino/genai/gguf.hpp"
#include "openvino/runtime/core.hpp"

namespace {
// llama-tokenize --ids prints "[1, 2, 3]": take every run of digits.
std::vector<int64_t> read_ids(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open ids file " + path);
    const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<int64_t> ids;
    for (size_t i = 0; i < s.size();) {
        if (s[i] < '0' || s[i] > '9') { i++; continue; }
        int64_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') v = v * 10 + (s[i++] - '0');
        ids.push_back(v);
    }
    return ids;
}

// log p(tok) from one logits row, in double (llama-perplexity: log_softmax).
double log_softmax(const float* logits, size_t n_vocab, int64_t tok) {
    const float max = *std::max_element(logits, logits + n_vocab);
    double sum = 0;
    for (size_t i = 0; i < n_vocab; i++) sum += std::exp(double(logits[i]) - max);
    return double(logits[tok]) - max - std::log(sum);
}

// n tokens at positions past .. past+n-1 (the runner derives positions from the mask length);
// returns the output tensor, whose one row is the last position's logits.
ov::Tensor step(ov::InferRequest& req, const int64_t* tokens, size_t n, size_t past) {
    std::vector<int64_t> ids(tokens, tokens + n), mask(past + n, 1);
    std::vector<int32_t> beam{0};
    req.set_tensor("input_ids", ov::Tensor(ov::element::i64, {1, n}, ids.data()));
    req.set_tensor("attention_mask", ov::Tensor(ov::element::i64, {1, past + n}, mask.data()));
    req.set_tensor("beam_idx", ov::Tensor(ov::element::i32, {1}, beam.data()));
    req.infer();
    return req.get_output_tensor();
}
}  // namespace

int main(int argc, char* argv[]) try {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0]
                  << " <model.gguf> <d1.json> <ids.txt> [N_CTX=512] [N_CHUNKS=all] [PAGED=1] [GGML_BACKEND=...] [GGML_BUCKETS=...]\n";
        return 1;
    }
    {  // self-check: uniform logits over 4 tokens give log p = -log 4
        const float u[4] = {0.5f, 0.5f, 0.5f, 0.5f};
        if (std::fabs(log_softmax(u, 4, 2) + std::log(4.0)) > 1e-9) throw std::runtime_error("log_softmax self-check failed");
    }
    ov::AnyMap properties{{"GGML_WEIGHTS", argv[1]}};
    size_t n_ctx = 512, n_chunks = SIZE_MAX;  // all chunks by default, as llama-perplexity --chunks -1
    bool paged = false;
    for (int i = 4; i < argc; ++i) {
        const std::string kv = argv[i];
        const std::string key = kv.substr(0, kv.find('='));
        const std::string value = kv.substr(kv.find('=') + 1);
        if (key == "N_CTX") {
            n_ctx = std::stoul(value);
        } else if (key == "N_CHUNKS") {
            n_chunks = std::stoul(value);
        } else if (key == "PAGED") {
            paged = value != "0";
        } else {
            properties[key] = value;
        }
    }
    if (paged) properties["GGML_PAGED"] = "YES";

    const std::vector<int64_t> ids = read_ids(argv[3]);
    if (ids.size() < 2 * n_ctx) throw std::runtime_error("need at least 2*N_CTX ids, got " + std::to_string(ids.size()));
    const ov::genai::GGUFTokenizer tokenizer(argv[1]);
    const int64_t bos = tokenizer.get_bos_token_id();
    const bool add_bos = ids[0] == bos;  // llama-tokenize adds BOS iff the model wants it
    const size_t n_chunk = std::min(n_chunks, ids.size() / n_ctx);
    const size_t first = n_ctx / 2;

    ov::Core core;
    auto compiled = core.compile_model(argv[2], "GGML", properties);
    ov::InferRequest req;
    std::unique_ptr<ov::genai::ContinuousBatchingPipeline> cb;
    ov::genai::GenerationConfig echo_only;
    if (paged) {
        ov::genai::SchedulerConfig sched;
        sched.enable_prefix_caching = false;  // every chunk gets fresh KV blocks
        cb = std::make_unique<ov::genai::ContinuousBatchingPipeline>(compiled, tokenizer, sched);
        echo_only.echo = true;
        echo_only.max_new_tokens = 0;
        echo_only.do_sample = false;
    } else {
        req = compiled.create_infer_request();
    }
    std::cout << "backend " << compiled.get_property("GGML_BACKEND").as<std::string>() << ", GGML_KV_CAPACITY "
              << compiled.get_property("GGML_KV_CAPACITY").as<uint64_t>()
              << (paged ? ", paged decoder (ContinuousBatchingPipeline, echo)" : ", stateful decoder")
              << "\nids " << ids.size() << ", N_CTX " << n_ctx << ", chunks " << n_chunk << ", bos " << bos
              << (add_bos ? " (set at each chunk start)" : " (ids don't start with BOS: not set)") << std::endl;

    double nll = 0, nll2 = 0;
    size_t count = 0;
    std::vector<int64_t> chunk(n_ctx);
    for (size_t c = 0; c < n_chunk; c++) {
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t* src = ids.data() + c * n_ctx;
        std::copy(src, src + n_ctx, chunk.begin());
        if (add_bos) chunk[0] = bos;
        if (paged) {
            // log_probs[j] = log p(chunk[j] | chunk[0..j-1]); entry 0 is GenAI's placeholder 1.0
            ov::Tensor input(ov::element::i64, {1, n_ctx});
            std::copy(chunk.begin(), chunk.end(), input.data<int64_t>());
            auto handle = cb->add_request(c, input, echo_only);
            while (cb->has_non_finished_requests()) cb->step();
            const auto outputs = handle->read_all();
            if (outputs.size() != 1) throw std::runtime_error("expected one output per chunk");
            const auto& lp = outputs[0].generated_log_probs;
            if (lp.size() != n_ctx)
                throw std::runtime_error("expected " + std::to_string(n_ctx) + " prompt log probs, got " + std::to_string(lp.size()));
            for (size_t p = first; p + 1 < n_ctx; p++) {
                const double v = -double(lp[p + 1]);
                nll += v;
                nll2 += v * v;
                count++;
            }
        } else {
            req.reset_state();  // new sequence: the runner's cached length goes to 0
            step(req, chunk.data(), first, 0);
            for (size_t p = first; p + 1 < n_ctx; p++) {
                const ov::Tensor out = step(req, chunk.data() + p, 1, p);
                const size_t n_vocab = out.get_shape().back();
                if (size_t(src[p + 1]) >= n_vocab) throw std::runtime_error("token id outside the vocabulary");
                const double v = -log_softmax(out.data<const float>(), n_vocab, src[p + 1]);
                nll += v;
                nll2 += v * v;
                count++;
            }
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[%zu] %.4f  (%.1f s)\n", c + 1, std::exp(nll / count), sec);
        std::fflush(stdout);
    }
    // llama-perplexity's Final estimate: uncertainty from the variance of the per-token NLL
    nll /= count;
    nll2 = nll2 / count - nll * nll;
    const double ppl = std::exp(nll);
    std::printf("Final estimate: PPL = %.4f +/- %.5f  (%zu tokens scored)\n", ppl,
                nll2 > 0 ? std::sqrt(nll2 / (count - 1)) * ppl : 0.0, count);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
}
