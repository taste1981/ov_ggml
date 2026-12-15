// Teacher-forced logits dump for the GGML device built from the GGUF frontend (no GenAI).
// Feeds the corpus token ids one token at a time (the standard decode path) and appends the
// logits row of every position to <out.bin> as f32. Position p's row predicts token p
// (i.e. was computed from prefix ids[0..p-1]).
//
// usage: dump_ggml <model.gguf> <ids.txt> <out.bin> [KEY=VALUE...]
//   properties: GGML_BACKEND (CPU|Vulkan0), GGML_CONTEXT_SIZE, GGML_PREFILL_BUCKETS

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "openvino/runtime/core.hpp"

int main(int argc, char* argv[]) try {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0] << " <model.gguf> <ids.txt> <out.bin> [KEY=VALUE...]\n";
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
    ov::AnyMap properties;
    for (int i = 4; i < argc; ++i) {
        const std::string kv = argv[i];
        properties[kv.substr(0, kv.find('='))] = kv.substr(kv.find('=') + 1);
    }

    ov::Core core;
    auto compiled = core.compile_model(argv[1], "GGML", properties);
    auto req = compiled.create_infer_request();

    std::ofstream out(argv[3], std::ios::binary);
    const size_t n = ids.size();
    size_t vocab = 0;
    for (size_t p = 1; p <= n; ++p) {
        req.set_tensor("input_ids", ov::Tensor(ov::element::i64, {1, 1}, &ids[p - 1]));
        std::vector<int64_t> mask(p, 1);
        req.set_tensor("attention_mask", ov::Tensor(ov::element::i64, {1, p}, mask.data()));
        std::vector<int32_t> beam{0};
        req.set_tensor("beam_idx", ov::Tensor(ov::element::i32, {1}, beam.data()));
        req.infer();
        const auto t = req.get_output_tensor();
        if (p == 1) {
            vocab = t.get_shape()[2];
        }
        const float* logits = static_cast<const float*>(t.data());
        out.write(reinterpret_cast<const char*>(logits), vocab * sizeof(float));
    }
    std::cout << "rows " << n << " vocab " << vocab << " bytes " << n * vocab * sizeof(float) << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
}
