# GGUF frontend + GGML/Vulkan vs llama.cpp/Vulkan — Panther Lake perf package

Two-stack prefill/decode comparison on the Panther Lake iGPU, following the methodology of
`reports/pantherlake_core-ultra-x7-358h/PERFORMANCE_NOTES.md` in the ov_ggml repository, with
larger prompts and no OpenVINO-GPU paths.

## Stacks

| Path | Device | What it measures |
| --- | --- | --- |
| GenAI + GGML (gguf_runtime) | `Vulkan0` | OpenVINO `ggml_gguf_runtime` + GenAI `ggml_gguf_runtime` builds, driven through **OpenVINO GenAI**: `LLMPipeline(model.gguf, "GGML", props)` in `perf_genai.exe`. Timings are GenAI's own perf metrics (raw inference durations: TTFT to the first token, TPOT per output token — no load/sampling overhead). |
| llama.cpp | `Vulkan0` | `llama-bench`, stock llama.cpp built with the Vulkan backend. |

Both stacks: 16384-token context, 1024-token prefill chunks (`-ub 1024` / `GGML_PREFILL_BUCKETS=1024`),
flash attention, f16 KV, greedy decode, no chat template, no EOS stop.

## Cases

Per model: prompts of nominally **2048, 4096, 8192 tokens** (`ids\prompt_text_<n>.txt`, the same
text on both sides), then **128 generated tokens**. 1 warm-up + 5 measured runs. Metrics: **TTFT**
= prefill time to the first token (ms), **TPOT** = per-token decode time (ms/token). The GGML side
reports medians of the 5 measured GenAI runs; llama-bench reports the average of its 5
repetitions. The GGML side feeds the text to the pipeline, so its actual prompt token count is
reported per run and shown in the summary (llama-bench pads its prompt to exactly `-p` tokens);
counts differ by the two tokenizers, as in the 2026-12-04 batch.

## How the GGML device chunks prefill and decode

The frontend builds **one** graph with dynamic token dimensions. At compile time the plugin
materializes **static graphs per shape** — this is where chunk sizes come from:

- **Prefill**: the prompt is split into bucket-sized passes, one `infer()` chunk per bucket. The
  bucket sizes are the `GGML_PREFILL_BUCKETS` property (default `64`; here `1024`, matching
  llama.cpp's `-ub 1024`). The runner picks the **largest bucket that fits the remaining
  prompt**, so 2048/4096/8192 tokens run as 2/4/8 whole-bucket passes with no remainder.
- **Recurrent models** (Qwen3.5 family): bucket graphs are only fed **whole chunks** (a padded
  row would enter the conv/SSM state), and their bucket sizes also halve down to 2, so any
  remainder decomposes into at most log2(1024) passes instead of one-token steps. This is new on
  the gguf_runtime branch (the 2026-12-04 batch ran these models one token per pass, 21–46x
  slower than llama.cpp).
- **Decode**: always **one token per step** (no speculative decoding), over KV-windowed graphs —
  a step graph attends over its graph's whole window, and the runner picks the smallest window
  (512, 1024, … slots) that covers the sequence, which keeps short sequences fast. At 8192+
  tokens the full-context window is used.
- llama.cpp builds its graphs per (batch, ubatch) dynamically, so its "chunks" are the ubatch
  size with the exact remainder as one smaller pass. With whole-bucket prompts and bucket ==
  ubatch, the two stacks run the same pass structure; llama.cpp saves one pass on remainders.

## Models (9, Q4_K_M)

Llama-3.2-1B-Instruct · TinyLlama-1.1B-Chat-v1.0 · Qwen3-4B · Qwen3.5-0.8B · Qwen3.5-4B ·
Phi-4-mini-instruct · gemma-4-E2B-it · gemma-4-E4B-it · gemma-4-12B-it

## Running

No Vulkan SDK or OpenVINO installation is needed on the target machine — the package carries the
binaries; the Vulkan loader comes with the Intel driver.

```
scripts\run_all.bat            runs every model x prompt on both stacks into results\
scripts\collect.py             aggregates results\*.txt into results\SUMMARY.md
```

## Assembling the package

Build the two stacks once (see `BUILD_GGUF_RUNTIME.md`), then copy into this layout:

```
bin_ggml\     perf_genai.exe          (src\ggml_requests, built against the ggml_gguf_runtime
              openvino_genai.dll        OpenVINO + GenAI builds)
              openvino_tokenizers.dll
              openvino.dll
              openvino_gguf_frontend.dll
              openvino_ggml_plugin.dll  (ggml inside)
              <tbb\bin>\*.dll           (from the OpenVINO tree)
bin_llamacpp\ llama-bench.exe          (llama.cpp dd6b945be, Vulkan backend)
              llama.dll  llama-common.dll  ggml.dll  ggml-base.dll  ggml-cpu.dll  ggml-vulkan.dll
models\       the 9 Q4_K_M GGUFs (Llama-3.2-1B-Instruct, TinyLlama-1.1B-Chat-v1.0, Qwen3-4B,
              Qwen3.5-0.8B, Qwen3.5-4B, Phi-4-mini-instruct, gemma-4-E2B-it, gemma-4-E4B-it,
              gemma-4-12B-it) — names must match run_all.bat's models\*.gguf scan
ids\          prompt_text_2048.txt, prompt_text_4096.txt, prompt_text_8192.txt (in this folder)
```

No Vulkan SDK or OpenVINO installation is needed on the target machine — the package carries the
binaries; the Vulkan loader comes with the Intel driver. `vulkan-1.dll` stays a system DLL.


Per case (what run_all.bat does):

```
rem GenAI + GGML device
bin_ggml\perf_genai.exe models\<model>.gguf ids\prompt_text_2048.txt 128 GGML_BACKEND=Vulkan0 GGML_CONTEXT_SIZE=16384 GGML_PREFILL_BUCKETS=1024 PERF_RUNS=5 > results\<model>.2048.ggml.txt

rem llama.cpp
bin_llamacpp\llama-bench.exe -m models\<model>.gguf -p 2048 -n 128 -ub 1024 -fa on -r 5 > results\<model>.2048.llamacpp.txt
```

Both stacks consume the same prompt text; llama-bench pads or truncates it to exactly `-p` tokens
with its own tokenizer, the GenAI side runs the text as is and reports its count.

## Notes

- `GGML_CONTEXT_SIZE=16384` covers 8192 prompt + 128 decode + scratch slots on the GGML side;
  llama-bench sizes its context from `-p` + `-n` automatically.
- The GenAI TTFT covers the prompt inference plus the first decode step (GenAI's definition);
  llama-bench's pp covers the prompt alone — one decode step of difference, negligible at these
  prompt lengths (the 2026-12-04 batch compared the same two quantities).
- The warm-up run on each stack also warms the shader caches; the measured runs follow it.
- If a model fails to load on the GGML side with "not enough memory", the driver's shared-RAM
  budget is the limit (gemma-4-12B is the heaviest at ~7.1 GiB of weights + 16k KV).
- Results go to `results\`; `collect.py` produces `results\SUMMARY.md` with TTFT/TPOT tables and
  llama.cpp/Vulkan ratios like the ov_ggml report.
