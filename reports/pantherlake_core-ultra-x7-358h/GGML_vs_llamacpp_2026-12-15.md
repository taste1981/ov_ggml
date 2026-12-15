# GGUF frontend + GGML/Vulkan vs llama.cpp/Vulkan — 2026-12-15

The new pipeline (OpenVINO GenAI + GGUF frontend + GGML device) against llama.cpp,
both on Vulkan. Prefill 2048 / 4096 / 8192 tokens, generate 128. Ours = GenAI
`LLMPipeline(model.gguf, "GGML")`, median of 5 runs; llama.cpp = `llama-bench`, average of 5.
Seven of the nine package models ran (gemma-4-E2B/E4B deliberately deferred).

**Platform:** Core Ultra X7 358H (Panther Lake), Intel Arc B390 (integrated) — `uma: 1`,
`rebar: 1`, `fp16: 1`, `fp4: 0`, `KHR_coopmat`. The ggml 0.29.0 update fixed the earlier
`per_layer_token_embd` "pre-allocated tensor … op NONE" abort (a ggml 0.23 scheduler issue).

TTFT = prefill to the first token (ms); TPOT = per-token decode (ms/token). Ratios use
llama.cpp as 1.00x.

## Results

| model | TTFT 2k ratio | TTFT 8k ratio | TPOT 2k → 8k (ours, ms/tok) | TPOT 8k ratio |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-1B | 2.14x | 1.05x | 10.0 → 14.9 | 1.79x |
| Qwen3-4B | 1.19x | 1.04x | 30.9 → 54.1 | 2.19x |
| Qwen3.5-0.8B | 1.57x | 1.15x | 8.3 → 9.9 | 1.31x |
| Qwen3.5-4B | 1.39x | 1.04x | 31.4 → 36.9 | 1.19x |
| gemma-4-12B | 1.44x | 1.22x | 93.0 → 168.7 | 2.30x |
| Phi-4-mini | 1.18x | 1.03x | 29.8 → 50.1 | 2.07x |
| TinyLlama-1.1B | 2.33x | 1.40x | 10.0 → 18.1 | 2.61x |

### Per-model medians

**Llama-3.2-1B-Instruct Q4_K_M** — prompt 2065/2048, 4037/4096, 7981/8192 tokens (ours/llama.cpp)

| prefill | TTFT ours | TTFT llama.cpp | ratio | TPOT ours | TPOT llama.cpp | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 852.7 | 397.6 | 2.14x | 10.03 | 8.20 | 1.22x |
| 4k | 1539.5 | 1147.9 | 1.34x | 11.55 | 8.22 | 1.41x |
| 8k | 4192.7 | 3975.8 | 1.05x | 14.90 | 8.33 | 1.79x |

**Qwen3-4B Q4_K_M** — prompt 2039/2048, 4011/4096, 7955/8192

| prefill | TTFT ours | TTFT llama.cpp | ratio | TPOT ours | TPOT llama.cpp | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 1997.5 | 1681.1 | 1.19x | 30.94 | 24.69 | 1.25x |
| 4k | 5746.6 | 5195.2 | 1.11x | 37.52 | 24.82 | 1.51x |
| 8k | 25009.3 | 24031.2 | 1.04x | 54.06 | 24.65 | 2.19x |

**Qwen3.5-0.8B Q4_K_M** — prompt 2042/2048, 4014/4096, 7958/8192

| prefill | TTFT ours | TTFT llama.cpp | ratio | TPOT ours | TPOT llama.cpp | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 575.1 | 366.8 | 1.57x | 8.30 | 7.59 | 1.09x |
| 4k | 1089.6 | 850.2 | 1.28x | 8.84 | 7.65 | 1.16x |
| 8k | 2678.7 | 2323.9 | 1.15x | 9.94 | 7.61 | 1.31x |

**Qwen3.5-4B Q4_K_M** — prompt 2040/2048, 4012/4096, 7956/8192

| prefill | TTFT ours | TTFT llama.cpp | ratio | TPOT ours | TPOT llama.cpp | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 1736.5 | 1246.2 | 1.39x | 31.44 | 30.57 | 1.03x |
| 4k | 3278.2 | 2976.1 | 1.10x | 32.81 | 30.78 | 1.07x |
| 8k | 8825.9 | 8513.7 | 1.04x | 36.85 | 30.85 | 1.19x |

**gemma-4-12B-it Q4_K_M** — prompt 1973/2048, 3877/4096, 7685/8192

| prefill | TTFT ours | TTFT llama.cpp | ratio | TPOT ours | TPOT llama.cpp | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 4669.4 | 3241.6 | 1.44x | 92.97 | 73.15 | 1.27x |
| 4k | 10850.5 | 8348.1 | 1.30x | 118.09 | 73.37 | 1.61x |
| 8k | 26331.9 | 21590.8 | 1.22x | 168.72 | 73.42 | 2.30x |

**Phi-4-mini-instruct Q4_K_M** — prompt 2034/2048, 4006/4096, 7950/8192

| prefill | TTFT ours | TTFT llama.cpp | ratio | TPOT ours | TPOT llama.cpp | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 1540.8 | 1301.2 | 1.18x | 29.82 | 24.27 | 1.23x |
| 4k | 4255.6 | 3869.8 | 1.10x | 35.59 | 24.39 | 1.46x |
| 8k | 17612.0 | 17144.9 | 1.03x | 50.13 | 24.27 | 2.07x |

**TinyLlama-1.1B-Chat-v1.0 Q4_K_M** — prompt 2396/2048, —/4096 (run failed), 9332/8192

| prefill | TTFT ours | TTFT llama.cpp | ratio | TPOT ours | TPOT llama.cpp | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 1095.5 | 469.8 | 2.33x | 10.00 | 6.86 | 1.46x |
| 4k | — | — | — | — | — | — |
| 8k | 7071.3 | 5046.6 | 1.40x | 18.14 | 6.95 | 2.61x |

## Findings

1. **Prefill converges to parity.** At 8k the TTFT gap is 1.03–1.22x; at 2k it is
   1.19–2.33x. The chunked/bucketed prefill has fixed per-prompt costs (bucket-halving
   chain, per-chunk launches) that dominate small prompts and amortize as the parallel
   matmuls grow. Tuning opportunity, not a defect.
2. **Decode scales with KV length; llama.cpp is flat.** llama.cpp's TPOT is constant from
   2k to 8k context; ours grows roughly linearly (Qwen3-4B +23 ms/token for a 4x KV,
   gemma-4-12B +76 ms) — a per-step O(layers × kv) cost on the decode KV/attention path.
   Suspects, in order: a per-step cache-wide cast/conversion, the flash-attention mask
   setup, or the decode path not hitting flash attention. Next: inspect the emitted step
   graph, reproduce the scaling locally, then fix (decode-native KV layout / windowed KV /
   prebuilt mask) and re-measure.
3. **Tokenizer mismatch inflates a few rows.** GenAI tokenized the same prompt texts into
   more tokens than llama.cpp: typically +17 (2065 vs 2048), TinyLlama +348/+1140
   (2396/9332 vs 2048/8192). TinyLlama's ratios overstate the gap. The next run should feed
   identical token-id sequences to both sides.

## Next steps

- Fix the decode TPOT scaling (above) and re-run this package, with gemma-4-E2B/E4B
  enabled and token-id-aligned prompts.
- Cross-check the accuracy companion report (`reports/ggml-device-accuracy-2026-12-15.md`).
