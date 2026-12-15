// Teacher-forced logits dump on llama.cpp (the KLD reference). Tokenizes <corpus.txt> with the
// model vocab (BOS added), decodes the whole sequence in one batch, and dumps
// llama_get_logits_ith(ctx, i) for every position i as f32 rows to <out.bin>. The ids go to
// <out.ids> (one per line) so the GGML-device dump can score exactly the same sequence.
// Row i predicts token i+1 (same convention as dump_ggml: row p-1 predicts token p).
//
// usage: dump_llamacpp <model.gguf> <corpus.txt> <out.ids> <out.bin> [n_gpu_layers] [n_batch]
// n_batch: 0 (default) = decode the whole corpus in one batch; 1 = per-token decodes (the
// apples-to-apples reference for the GGML device's per-token path).

#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "llama.h"

int main(int argc, char* argv[]) try {
    if (argc < 5) {
        std::cerr << "usage: " << argv[0] << " <model.gguf> <corpus.txt> <out.ids> <out.bin> [n_gpu_layers] [n_batch]\n";
        return 1;
    }
    const int ngl = argc > 5 ? std::stoi(argv[5]) : 0;
    const int n_batch = argc > 6 ? std::stoi(argv[6]) : 0;

    llama_backend_init();
    // llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model* model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        std::cerr << "failed to load " << argv[1] << "\n";
        return 1;
    }
    const llama_vocab* vocab = llama_model_get_vocab(model);

    std::ifstream in(argv[2]);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<llama_token> tokens(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), static_cast<int>(text.size()), tokens.data(),
                           static_cast<int>(tokens.size()), /*add_special=*/true, /*parse_special=*/false);
    if (n < 0) {
        tokens.resize(-n);
        n = llama_tokenize(vocab, text.c_str(), static_cast<int>(text.size()), tokens.data(),
                           static_cast<int>(tokens.size()), true, false);
    }
    tokens.resize(n);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n);
    cparams.n_batch = static_cast<uint32_t>(n);
    cparams.n_ubatch = static_cast<uint32_t>(n);  // no internal splitting: keep the logits flags intact
    llama_context* ctx = llama_new_context_with_model(model, cparams);
    if (!ctx) {
        std::cerr << "failed to create context for " << n << " tokens\n";
        return 1;
    }

    // One batch covering the whole corpus (all positions get logits), or per-token decodes
    // (n_batch=1 is the apples-to-apples reference for the GGML device's per-token path).
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::ofstream out(argv[4], std::ios::binary);
    const int step = n_batch > 0 ? n_batch : n;
    for (int start = 0; start < n; start += step) {
        const int size = step < n - start ? step : n - start;
        std::vector<llama_token> bt(tokens.begin() + start, tokens.begin() + start + size);
        std::vector<int8_t> want_logits(size, 1);
        llama_batch batch = llama_batch_get_one(bt.data(), size);
        batch.logits = want_logits.data();  // get_one leaves logits null
        std::vector<llama_pos> pos;
        if (step < n) {  // chunked mode needs explicit global positions
            pos.resize(size);
            for (int i = 0; i < size; ++i) {
                pos[i] = static_cast<llama_pos>(start + i);
            }
            batch.pos = pos.data();
        }
        if (llama_decode(ctx, batch) != 0) {
            std::cerr << "decode failed at " << start << "\n";
            return 1;
        }
        // llama_get_logits_ith addresses positions within the LAST decode only, so dump each
        // batch's rows right away (single-batch mode dumps everything in one go here).
        for (int i = 0; i < size; ++i) {
            const float* logits = llama_get_logits_ith(ctx, i);
            if (!logits) {
                std::cerr << "get_logits_ith(" << i << ") returned null\n";
                return 1;
            }
            out.write(reinterpret_cast<const char*>(logits), n_vocab * sizeof(float));
        }
    }
    std::cerr << "decode ok\n";

    std::ofstream ids_out(argv[3]);
    for (llama_token t : tokens) {
        ids_out << t << "\n";
    }
    std::cerr << "dump ok\n";
    std::cout << "rows " << n << " vocab " << n_vocab << " bytes " << static_cast<size_t>(n) * n_vocab * sizeof(float)
              << std::endl;
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
}
