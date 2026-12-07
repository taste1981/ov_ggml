# Performance notes: Four GGUF paths on Intel integrated graphics

Nine Q4_K_M models were measured in the 2026-12-04 batch. Batch IDs identify the source summaries in `llama-work-note/results/compare-gpu-4paths`.

## Tested models

- [Llama-3.2-1B-Instruct Q4_K_M](#llama-32-1b-instruct-q4_k_m)
- [TinyLlama-1.1B-Chat-v1.0 Q4_K_M](#tinyllama-11b-chat-v10-q4_k_m)
- [Qwen3-4B Q4_K_M](#qwen3-4b-q4_k_m)
- [Qwen3.5-0.8B Q4_K_M](#qwen35-08b-q4_k_m)
- [Qwen3.5-4B Q4_K_M](#qwen35-4b-q4_k_m)
- [Phi-4-mini-instruct Q4_K_M](#phi-4-mini-instruct-q4_k_m)
- [Gemma-4-E2B-IT Q4_K_M](#gemma-4-e2b-it-q4_k_m)
- [Gemma-4-E4B-IT Q4_K_M](#gemma-4-e4b-it-q4_k_m)
- [Gemma-4-12B-IT Q4_K_M](#gemma-4-12b-it-q4_k_m)

## Shared configuration

All runs target the Intel integrated GPU (`Intel(R) Arc(TM) B390 GPU`, driver `32.0.101.9175`) on a Windows system with a Core Ultra X7 358H (Panther Lake). Each completed case has **1 warm-up and 5 measured runs**. Each run requests **32 output tokens**, uses greedy decoding, ignores EOS, and applies no chat template.

| Path | Device | Model input | Context and execution settings |
| --- | --- | --- | --- |
| llama.cpp + Vulkan | `Vulkan0` | GGUF via llama.cpp | 4096-token context; `-ub 1024`; flash attention and f16 KV requested |
| llama.cpp + OV | `GPU` | GGUF via llama.cpp | 4096-token context; `-ub 1024`; flash attention and f16 KV requested |
| GenAI + Vulkan | `Vulkan0` | Exported GGML graphs via the GGML device | `n_kv=4096`; 1024-token prefill bucket; 1-token decode graph; flash attention and KV settings encoded in the graphs |
| GenAI + OV (ovfe) | `GPU` | OpenVINO GGUF frontend | Default GPU queue; effective KV capacity, KV precision, and flash attention settings were not verified |
| GenAI + OV (reader) | `GPU` | GenAI GGUF reader | Default GPU queue; effective KV capacity, KV precision, and flash attention settings were not verified |

**Builds:** llama.cpp `20260904-64a155`, OpenVINO `20261202-431f58`, GenAI `20261202-4827b1`, graph generator `20261130-a1dae8`.

**Reading the tables:** Values are medians of the measured runs. **TTFT (ms)** is prompt inference time up to the first token's logits; **TPOT (ms/token)** is inference time per subsequent token. The timings use llama.cpp's prompt/eval times and GenAI's raw inference durations, excluding model loading, sampling, and pipeline overhead. Ratios use llama.cpp + Vulkan as `1.00x` for the same model, prompt, and metric. Prompt labels are nominal; the prompt-token tables show actual counts, with `-` indicating no recorded count.

## Llama-3.2-1B-Instruct Q4_K_M

Batch: `20261204-111847` (`Llama-3.2-1B-Instruct-Q4_K_M/perf-compare/summary-20261204-111847.md`). All five configurations completed at every prompt length. See the [saved output excerpts](OUTPUT_NOTES.md#llama-32-1b-instruct-q4_k_m).

**Prompt tokens**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 6 | 6 | 6 | 6 | 6 |
| 250 | 238 | 238 | 238 | 238 | 238 |
| 1000 | 971 | 971 | 971 | 971 | 971 |
| 2000 | 1937 | 1937 | 1937 | 1937 | 1937 |

**TTFT (ms)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 10.5 (1.00x) | 61.7 (5.88x) | 167.7 (15.97x) | 13.4 (1.28x) | 14.0 (1.33x) |
| 250 | 48.4 (1.00x) | 370.6 (7.66x) | 169.1 (3.50x) | 23.6 (0.49x) | 27.0 (0.56x) |
| 1000 | 183.4 (1.00x) | 400.4 (2.18x) | 191.3 (1.04x) | 86.4 (0.47x) | 96.7 (0.53x) |
| 2000 | 415.2 (1.00x) | 1035.5 (2.49x) | 418.1 (1.01x) | 199.5 (0.48x) | 199.5 (0.48x) |

**TPOT (ms/token)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 8.2 (1.00x) | 12.1 (1.47x) | 8.7 (1.06x) | 10.3 (1.25x) | 11.0 (1.34x) |
| 250 | 8.5 (1.00x) | 12.4 (1.47x) | 9.1 (1.07x) | 10.5 (1.23x) | 11.2 (1.32x) |
| 1000 | 8.9 (1.00x) | 14.1 (1.58x) | 9.6 (1.08x) | 11.1 (1.24x) | 11.8 (1.32x) |
| 2000 | 9.5 (1.00x) | 17.4 (1.84x) | 10.7 (1.13x) | 11.9 (1.26x) | 12.6 (1.33x) |

## TinyLlama-1.1B-Chat-v1.0 Q4_K_M

Batch: `20261204-112510` (`tinyllama-1.1b-chat-v1.0.Q4_K_M/perf-compare/summary-20261204-112510.md`). All five configurations completed at every prompt length.

- **llama.cpp + OV:** At prompt 2000, TTFT reached 7846.7 ms (16.00x llama.cpp + Vulkan).
- **Input comparison:** At prompts 1000 and 2000, GenAI logged 1076 and 2167 input tokens, versus 1070 and 2155 for llama.cpp. The ratios compare the same prompt text, not identical token sequences. See the [saved output excerpts](OUTPUT_NOTES.md#tinyllama-11b-chat-v10-q4_k_m).

**Prompt tokens**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 6 | 6 | 6 | 6 | 6 |
| 250 | 272 | 272 | 272 | 272 | 272 |
| 1000 | 1070 | 1070 | 1076 | 1076 | 1076 |
| 2000 | 2155 | 2155 | 2167 | 2167 | 2167 |

**TTFT (ms)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 10.6 (1.00x) | 66.2 (6.25x) | 179.1 (16.91x) | 14.0 (1.32x) | 14.5 (1.37x) |
| 250 | 105.9 (1.00x) | 382.4 (3.61x) | 180.6 (1.71x) | 27.0 (0.25x) | 30.2 (0.28x) |
| 1000 | 221.1 (1.00x) | 587.6 (2.66x) | 378.9 (1.71x) | 79.9 (0.36x) | 82.9 (0.37x) |
| 2000 | 490.5 (1.00x) | 7846.7 (16.00x) | 652.5 (1.33x) | 277.3 (0.57x) | 272.6 (0.56x) |

**TPOT (ms/token)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 6.9 (1.00x) | 10.6 (1.55x) | 7.7 (1.12x) | 8.3 (1.20x) | 8.7 (1.27x) |
| 250 | 7.1 (1.00x) | 11.0 (1.55x) | 8.0 (1.12x) | 8.6 (1.20x) | 9.0 (1.26x) |
| 1000 | 7.9 (1.00x) | 12.4 (1.56x) | 8.7 (1.09x) | 9.4 (1.18x) | 9.9 (1.25x) |
| 2000 | 9.1 (1.00x) | 14.9 (1.64x) | 9.5 (1.05x) | 10.6 (1.16x) | 11.0 (1.21x) |

## Qwen3-4B Q4_K_M

Batch: `20261204-124628` (`Qwen3-4B-Q4_K_M/perf-compare/summary-20261204-124628.md`). All five configurations completed at every prompt length.

- **llama.cpp + OV and GenAI + OV (reader):** At prompt 5, the saved samples repeatedly said `"The capital of Paris is Paris."`. See the [saved output excerpts](OUTPUT_NOTES.md#qwen3-4b-q4_k_m).

**Prompt tokens**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 5 | 5 | 5 | 5 | 5 |
| 250 | 237 | 237 | 237 | 237 | 237 |
| 1000 | 970 | 970 | 970 | 970 | 970 |
| 2000 | 1946 | 1946 | 1946 | 1946 | 1946 |

**TTFT (ms)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 28.5 (1.00x) | 98.5 (3.46x) | 600.4 (21.09x) | 31.1 (1.09x) | 32.0 (1.12x) |
| 250 | 167.3 (1.00x) | 422.2 (2.52x) | 608.6 (3.64x) | 76.5 (0.46x) | 87.7 (0.52x) |
| 1000 | 745.2 (1.00x) | 702.0 (0.94x) | 741.7 (1.00x) | 248.9 (0.33x) | 270.6 (0.36x) |
| 2000 | 1780.6 (1.00x) | 1851.1 (1.04x) | 1795.5 (1.01x) | 588.8 (0.33x) | 622.1 (0.35x) |

**TPOT (ms/token)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 24.6 (1.00x) | 36.5 (1.48x) | 26.0 (1.06x) | 29.0 (1.18x) | 30.0 (1.22x) |
| 250 | 25.5 (1.00x) | 38.0 (1.49x) | 27.8 (1.09x) | 29.4 (1.16x) | 30.3 (1.19x) |
| 1000 | 27.4 (1.00x) | 48.6 (1.77x) | 30.6 (1.12x) | 30.8 (1.13x) | 31.6 (1.15x) |
| 2000 | 30.5 (1.00x) | 64.9 (2.13x) | 36.5 (1.20x) | 32.7 (1.07x) | 33.3 (1.09x) |

## Qwen3.5-0.8B Q4_K_M

Batch: `20261204-174038` (`Qwen3.5-0.8B-Q4_K_M/perf-compare/summary-20261204-174038.md`). Both llama.cpp paths, GenAI + Vulkan, and GenAI + OV (ovfe) completed at all four prompt lengths.

- **GenAI + OV (reader):** Failed during GGUF loading with `gguf_tensor_to_f16 failed` and exited with code `2`.
- **GenAI + Vulkan:** Partial chunks cannot be padded to `b1024` for this recurrent/hybrid model, so prompts shorter than 1024 tokens (and the remainder after a 1024-token chunk at prompt 2000) ran one token at a time via `b1`, leading to 1836.0–8587.9 ms TTFT at prompts 250–2000 (21–46x llama.cpp + Vulkan).
- **Input comparison:** At prompts 250, 1000, and 2000, GenAI logged 237, 992, and 1990 input tokens, versus 236, 974, and 1956 for llama.cpp. The ratios compare the same prompt text, not identical token sequences. See the [saved output excerpts](OUTPUT_NOTES.md#qwen35-08b-q4_k_m).

**Prompt tokens**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 5 | 5 | 5 | 5 | - |
| 250 | 236 | 236 | 237 | 237 | - |
| 1000 | 974 | 974 | 992 | 992 | - |
| 2000 | 1956 | 1956 | 1990 | 1990 | - |

**TTFT (ms)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 18.2 (1.00x) | 113.1 (6.21x) | 35.9 (1.97x) | 28.2 (1.54x) | Exit 2 |
| 250 | 51.9 (1.00x) | 476.4 (9.18x) | 1836.0 (35.38x) | 48.7 (0.94x) | Exit 2 |
| 1000 | 182.7 (1.00x) | 568.1 (3.11x) | 8380.5 (45.88x) | 129.9 (0.71x) | Exit 2 |
| 2000 | 400.0 (1.00x) | 906.5 (2.27x) | 8587.9 (21.47x) | 277.5 (0.69x) | Exit 2 |

**TPOT (ms/token)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 8.2 (1.00x) | 26.8 (3.27x) | 7.5 (0.91x) | 12.2 (1.50x) | Exit 2 |
| 250 | 7.5 (1.00x) | 27.2 (3.64x) | 8.5 (1.14x) | 11.9 (1.59x) | Exit 2 |
| 1000 | 7.8 (1.00x) | 27.8 (3.59x) | 8.9 (1.15x) | 12.1 (1.57x) | Exit 2 |
| 2000 | 8.2 (1.00x) | 27.6 (3.37x) | 8.9 (1.09x) | 12.9 (1.58x) | Exit 2 |

## Qwen3.5-4B Q4_K_M

Batch: `20261204-114832` (`Qwen3.5-4B-Q4_K_M/perf-compare/summary-20261204-114832.md`). Both llama.cpp paths, GenAI + Vulkan, and GenAI + OV (ovfe) completed at all four prompt lengths.

- **GenAI + OV (reader):** Failed during GGUF loading with `gguf_tensor_to_f16 failed` and exited with code `2`.
- **GenAI + Vulkan:** As with [Qwen3.5-0.8B](#qwen35-08b-q4_k_m), partial chunks cannot be padded to `b1024`, leading to 7055.1–32679.7 ms TTFT at prompts 250–2000 (22–45x llama.cpp + Vulkan).
- **Input comparison:** At prompts 250, 1000, and 2000, GenAI logged 237, 992, and 1990 input tokens, versus 236, 974, and 1956 for llama.cpp. The ratios compare the same prompt text, not identical token sequences. See the [saved output excerpts](OUTPUT_NOTES.md#qwen35-4b-q4_k_m).

**Prompt tokens**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 5 | 5 | 5 | 5 | - |
| 250 | 236 | 236 | 237 | 237 | - |
| 1000 | 974 | 974 | 992 | 992 | - |
| 2000 | 1956 | 1956 | 1990 | 1990 | - |

**TTFT (ms)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 36.2 (1.00x) | 150.8 (4.16x) | 146.5 (4.04x) | 47.7 (1.32x) | Exit 2 |
| 250 | 177.9 (1.00x) | 542.7 (3.05x) | 7055.1 (39.65x) | 128.0 (0.72x) | Exit 2 |
| 1000 | 705.4 (1.00x) | 975.9 (1.38x) | 31405.1 (44.52x) | 391.8 (0.56x) | Exit 2 |
| 2000 | 1475.0 (1.00x) | 2700.9 (1.83x) | 32679.7 (22.16x) | 796.0 (0.54x) | Exit 2 |

**TPOT (ms/token)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 29.6 (1.00x) | 60.1 (2.03x) | 29.6 (1.00x) | 38.4 (1.30x) | Exit 2 |
| 250 | 29.5 (1.00x) | 60.5 (2.05x) | 30.9 (1.04x) | 38.6 (1.31x) | Exit 2 |
| 1000 | 30.5 (1.00x) | 65.0 (2.13x) | 33.3 (1.09x) | 39.7 (1.30x) | Exit 2 |
| 2000 | 31.6 (1.00x) | 73.6 (2.33x) | 33.4 (1.06x) | 39.9 (1.26x) | Exit 2 |

## Phi-4-mini-instruct Q4_K_M

Batch: `20261204-183345` (`microsoft_Phi-4-mini-instruct-Q4_K_M/perf-compare/summary-20261204-183345.md`). Both llama.cpp paths, GenAI + Vulkan, and GenAI + OV (ovfe) completed at all four prompt lengths.

- **llama.cpp + OV:** Prefill took 10639.5–351350.6 ms (257–382x llama.cpp + Vulkan) and decode took 8930.8–9566.4 ms/token (344–367x). The cause was not established.
- **GenAI + OV (reader):** Failed during GGUF loading with `gguf_tensor_to_f16 failed` and exited with code `2`.
- **Input comparison:** At prompts 250, 1000, and 2000, GenAI logged 235, 991, and 1979 input tokens, versus 234, 967, and 1932 for llama.cpp. The ratios compare the same prompt text, not identical token sequences. See the [saved output excerpts](OUTPUT_NOTES.md#phi-4-mini-instruct-q4_k_m).

**Prompt tokens**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 5 | 5 | 5 | 5 | - |
| 250 | 234 | 234 | 235 | 235 | - |
| 1000 | 967 | 967 | 991 | 991 | - |
| 2000 | 1932 | 1932 | 1979 | 1979 | - |

**TTFT (ms)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 27.9 (1.00x) | 10639.5 (381.89x) | 483.8 (17.37x) | 41.6 (1.49x) | Exit 2 |
| 250 | 130.1 (1.00x) | 46209.8 (355.27x) | 491.8 (3.78x) | 75.4 (0.58x) | Exit 2 |
| 1000 | 587.2 (1.00x) | 179712.4 (306.07x) | 590.8 (1.01x) | 284.6 (0.48x) | Exit 2 |
| 2000 | 1368.1 (1.00x) | 351350.6 (256.82x) | 1396.1 (1.02x) | 657.2 (0.48x) | Exit 2 |

**TPOT (ms/token)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 24.3 (1.00x) | 8930.8 (366.92x) | 25.4 (1.04x) | 33.0 (1.36x) | Exit 2 |
| 250 | 24.8 (1.00x) | 8979.8 (362.38x) | 26.3 (1.06x) | 33.1 (1.34x) | Exit 2 |
| 1000 | 26.1 (1.00x) | 9426.4 (361.72x) | 27.9 (1.07x) | 34.5 (1.32x) | Exit 2 |
| 2000 | 27.8 (1.00x) | 9566.4 (343.62x) | 31.0 (1.11x) | 36.0 (1.29x) | Exit 2 |

## Gemma-4-E2B-IT Q4_K_M

Batch: `20261204-141737` (`google_gemma-4-E2B-it-Q4_K_M/perf-compare/summary-20261204-141737.md`). Both Vulkan paths and GenAI + OV (ovfe) completed at all four prompt lengths.

- **llama.cpp + OV:** Completed prompts 5, 250, and 1000, but exited with code `1` at prompt 2000 due to an OpenVINO shape inference error (`opset1::Add`, inconsistent argument shapes).
- **GenAI + OV (ovfe):** Decode took 61.8–64.9 ms/token (3.15–3.63x llama.cpp + Vulkan).
- **GenAI + OV (reader):** Failed during GGUF loading with `gguf_tensor_to_f16 failed` and exited with code `2`.
- **Input comparison:** At prompts 1000 and 2000, GenAI logged 982 and 1970 input tokens, versus 964 and 1934 for llama.cpp. See the [saved output excerpts](OUTPUT_NOTES.md#gemma-4-e2b-it-q4_k_m).

**Prompt tokens**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 6 | 6 | 6 | 6 | - |
| 250 | 233 | 233 | 233 | 233 | - |
| 1000 | 964 | 964 | 982 | 982 | - |
| 2000 | 1934 | - | 1970 | 1970 | - |

**TTFT (ms)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 26.7 (1.00x) | 92.1 (3.45x) | 348.4 (13.03x) | 39.8 (1.49x) | Exit 2 |
| 250 | 142.4 (1.00x) | 480.1 (3.37x) | 354.5 (2.49x) | 50.9 (0.36x) | Exit 2 |
| 1000 | 480.8 (1.00x) | 475.6 (0.99x) | 441.6 (0.92x) | 141.9 (0.30x) | Exit 2 |
| 2000 | 1004.7 (1.00x) | Exit 1 | 976.1 (0.97x) | 301.4 (0.30x) | Exit 2 |

**TPOT (ms/token)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 17.9 (1.00x) | 28.1 (1.57x) | 19.3 (1.08x) | 64.9 (3.63x) | Exit 2 |
| 250 | 18.1 (1.00x) | 28.1 (1.55x) | 22.0 (1.21x) | 62.7 (3.46x) | Exit 2 |
| 1000 | 19.2 (1.00x) | 29.1 (1.52x) | 22.9 (1.20x) | 62.3 (3.25x) | Exit 2 |
| 2000 | 19.6 (1.00x) | Exit 1 | 23.0 (1.17x) | 61.8 (3.15x) | Exit 2 |

## Gemma-4-E4B-IT Q4_K_M

Batch: `20261204-160640` (`google_gemma-4-E4B-it-Q4_K_M/perf-compare/summary-20261204-160640.md`). Both Vulkan paths and GenAI + OV (ovfe) completed at all four prompt lengths.

- **llama.cpp + OV:** Completed prompts 5, 250, and 1000, but exited with code `1` at prompt 2000 with the same `opset1::Add` shape mismatch as [Gemma-4-E2B](#gemma-4-e2b-it-q4_k_m).
- **GenAI + OV (reader):** Failed during GGUF loading with `gguf_tensor_to_f16 failed` and exited with code `2`.
- **Input comparison:** At prompts 1000 and 2000, GenAI logged 982 and 1970 input tokens, versus 964 and 1934 for llama.cpp. See the [saved output excerpts](OUTPUT_NOTES.md#gemma-4-e4b-it-q4_k_m).

**Prompt tokens**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 6 | 6 | 6 | 6 | - |
| 250 | 233 | 233 | 233 | 233 | - |
| 1000 | 964 | 964 | 982 | 982 | - |
| 2000 | 1934 | - | 1970 | 1970 | - |

**TTFT (ms)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 70.3 (1.00x) | 124.2 (1.77x) | 682.5 (9.71x) | 44.1 (0.63x) | Exit 2 |
| 250 | 379.9 (1.00x) | 470.2 (1.24x) | 689.2 (1.81x) | 85.8 (0.23x) | Exit 2 |
| 1000 | 961.1 (1.00x) | 741.6 (0.77x) | 778.9 (0.81x) | 255.7 (0.27x) | Exit 2 |
| 2000 | 1713.3 (1.00x) | Exit 1 | 1667.9 (0.97x) | 552.7 (0.32x) | Exit 2 |

**TPOT (ms/token)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 35.5 (1.00x) | 49.0 (1.38x) | 34.3 (0.97x) | 37.8 (1.07x) | Exit 2 |
| 250 | 33.1 (1.00x) | 49.0 (1.48x) | 39.9 (1.21x) | 38.5 (1.16x) | Exit 2 |
| 1000 | 35.1 (1.00x) | 51.9 (1.48x) | 42.5 (1.21x) | 40.9 (1.16x) | Exit 2 |
| 2000 | 36.7 (1.00x) | Exit 1 | 43.6 (1.19x) | 43.7 (1.19x) | Exit 2 |

## Gemma-4-12B-IT Q4_K_M

Batch: `20261204-133140` (`gemma-4-12b-it-Q4_K_M/perf-compare/summary-20261204-133140.md`). Both llama.cpp paths, GenAI + Vulkan, and GenAI + OV (ovfe) completed at all four prompt lengths.

- **GenAI + OV (reader):** Exited with code `2` (`invalid unordered_map<K, T> key`).
- **llama.cpp + OV, timed with output errors:** At prompt 2000, the saved sample repeated channel markers.
- **Input comparison:** At prompts 1000 and 2000, GenAI logged 982 and 1970 input tokens, versus 964 and 1934 for llama.cpp. See the [saved output excerpts](OUTPUT_NOTES.md#gemma-4-12b-it-q4_k_m).

**Prompt tokens**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 6 | 6 | 6 | 6 | - |
| 250 | 233 | 233 | 233 | 233 | - |
| 1000 | 964 | 964 | 982 | 982 | - |
| 2000 | 1934 | 1934 | 1970 | 1970 | - |

**TTFT (ms)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 80.2 (1.00x) | 173.3 (2.16x) | 1908.7 (23.81x) | 82.5 (1.03x) | Exit 2 |
| 250 | 394.7 (1.00x) | 1231.1 (3.12x) | 1887.0 (4.78x) | 163.6 (0.41x) | Exit 2 |
| 1000 | 2199.6 (1.00x) | 975.4 (0.44x) | 2186.3 (0.99x) | 593.7 (0.27x) | Exit 2 |
| 2000 | 4749.2 (1.00x) | 2861.1 (0.60x) | 4866.3 (1.02x) | 1340.6 (0.28x) | Exit 2 |

**TPOT (ms/token)**

| Prompt | llama.cpp + Vulkan | llama.cpp + OV | GenAI + Vulkan | GenAI + OV (ovfe) | GenAI + OV (reader) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 68.8 (1.00x) | 118.8 (1.73x) | 70.3 (1.02x) | 78.6 (1.14x) | Exit 2 |
| 250 | 69.7 (1.00x) | 121.2 (1.74x) | 72.9 (1.05x) | 79.5 (1.14x) | Exit 2 |
| 1000 | 74.4 (1.00x) | 144.8 (1.95x) | 77.9 (1.05x) | 82.5 (1.11x) | Exit 2 |
| 2000 | 78.5 (1.00x) | 145.6 (1.85x) | 81.6 (1.04x) | 86.1 (1.10x) | Exit 2 |
