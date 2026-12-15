# Accuracy tooling: greedy and KLD checks vs llama.cpp

How the GGUF-frontend + GGML-device stack is verified against llama.cpp on a
teacher-forced text corpus. Results and methodology: `reports/ggml-device-accuracy-2026-12-15.md`.

The three Python scripts here hard-code the development machine's paths (OpenVINO/GenAI build
outputs, llama.cpp checkout, model directory) in constants at the top of each file — adjust
them for your tree before running.

## Pieces

| file | what it is |
| :-- | :-- |
| `../src/ggml_requests/dump_ggml.cpp` | our side: compiles the `.gguf` on the `GGML` device and dumps per-position logits (one token per decode — the device's native path) |
| `../src/llamacpp_dump/dump_llamacpp.cpp` | reference: dumps llama.cpp's per-position logits, either as one whole-corpus batch or per-token (`n_batch` argument) |
| `../src/llamacpp_dump/qwen4exp_test_patch.diff` | llama.cpp test-infra patch (qwen4exp only): maps the `qwen4` tokenizer pre-type to QWEN35 and disables the fused hyper-connection ops so the A/B compares unfused graphs |
| `kld_compare.py` | per-position KLD (llama.cpp's perplexity formula, −16 log-prob cutoff), PPL vs gold tokens, same-top rate, p_diff — one pair of dumps |
| `kld_sweep.py` | runs both dump drivers + `kld_compare.py` over a model list |
| `level1_sweep.py` | greedy-text sweep: GenAI `LLMPipeline` on the GGML device vs `llama-cli`, same raw prompt, classifies identical / near-tie / diverged |
| `make_corpus.py` | downloads wikitext-2-raw (llama.cpp's mirror) and writes the corpus slices |

## Build the dump drivers

`dump_ggml` builds with the `ggml_requests` project (see `BUILD_GGUF_RUNTIME.md`).
`dump_llamacpp` is a tiny CMake project against a llama.cpp build tree (it links `llama.lib`
and the `llama.h`/`ggml.h` headers — no llama.cpp source changes, except the optional qwen4exp
test patch above):

```bat
cmake -S <package>\src\llamacpp_dump -B build\llamacpp_dump -G "Visual Studio 17 2022" -A x64 ^
    -DLLAMA_CPP_DIR=<llama.cpp tree> -DLLAMA_CPP_BUILD=<llama.cpp build dir>
cmake --build build\llamacpp_dump --config Release
```

The default paths point at the tree that produced the 2026-12-15 numbers (llama.cpp
`dd6b945be`, whose vendored ggml is exactly 0.29.0 — the same release the GGML device pins).

## Run a KLD check

```bat
rem llama.cpp reference: batched whole-corpus decode, then per-token decode
build\llamacpp_dump\Release\dump_llamacpp.exe model.gguf corpus_4000.txt ids.txt llama_batched.bin 0 0
build\llamacpp_dump\Release\dump_llamacpp.exe model.gguf corpus_4000.txt ids.txt llama_token.bin 0 1

rem our stack: same ids, per-token decode on the GGML device (CPU here)
build\ggml_requests\Release\dump_ggml.exe model.gguf ids.txt ggml.bin GGML_BACKEND=CPU

python scripts\accuracy\kld_compare.py ids.txt llama_batched.bin ggml.bin "model vs llama-batched"
python scripts\accuracy\kld_compare.py ids.txt llama_token.bin   ggml.bin "model vs llama-token"
```

`kld_sweep.py` does all of the above per model. Reading the numbers: the same-build
batched-vs-token KLD (≈ 0.0015) is the measurement noise floor; a model at the floor means
the two stacks produce the same output distributions.

## Run the greedy sweep

`level1_sweep.py` re-runs the 35-model short-prompt comparison from
`reports/ggml-device-accuracy-2026-12-15.md`: `llama-cli` (greedy, passthrough chat template)
vs `ggml_llm` on the GGML device (`RAW_PROMPT=1`), both configs (default buckets and
512 slots / 8-token buckets). llama.cpp print-stream quirks on Windows (display goes to
stderr only when it is a terminal; the trailing empty `"> "` before `Exiting...`) are handled
inside the script.

## llama.cpp API gotchas the drivers encode

- `llama_batch_get_one` leaves `logits == nullptr` — allocate the array before writing it.
- With the default `n_ubatch` (512), larger batches are split internally and the per-position
  logits flags get lost — the driver sets `n_ubatch = n`.
- `llama_get_logits_ith` addresses positions within the last decode only — per-token mode
  dumps each row right after its decode.
