# Perplexity of the GGML device against llama.cpp on Intel Core Ultra 9 285K (Arrow Lake)

This report records the perplexity measurements behind [gap N8](../../docs/GAP_ANALYSIS.md#3-new-gaps-found-by-testing): the earlier tests only compared output text between paths, not accuracy.

- **Stateful decoder:** On wikitext-2, the GGML device gives the same perplexity as llama.cpp on the same GGUF for all 11 models tested, on the CPU and on the Intel iGPU (`Vulkan1`). On the same device, the total PPL differs from llama.cpp's by -1.30% to +0.52% on the CPU and by -0.97% to +0.28% on `Vulkan1`. llama.cpp's own `Vulkan1` and CPU results differ by -2.74% to +0.36%.
- **Paged decoder (`GGML_PAGED=YES`):** The same holds for the 9 non-recurrent models: -0.78% to +0.80% on the CPU and -0.08% to +0.12% on `Vulkan1`. For the two recurrent models (Qwen3.5-0.8B and 4B), the paged decoder's PPL is **2.5 to 4.2 times llama.cpp's** on both devices, with no error reported. This is recorded as [finding 21](../../docs/GAP_ANALYSIS_PERF.md#2-new-gaps-found-by-testing); its cause has not been located.
- **Per chunk:** On `Vulkan1`, for both decoders and every model except the paged recurrent ones, the largest per-chunk difference between the GGML device and llama.cpp is no larger than the one between llama.cpp's own CPU and `Vulkan1` results. On the CPU it is of the same size, at most 1.5 times that reference (stateful Qwen3-4B: 2.91% against 1.92%).
- **Coverage:** 9 architectures (llama, qwen3, phi3, maincoder, nanbeige, gemma4 with and without per-layer embeddings, and the recurrent qwen35), on the CPU and `Vulkan1`, with both decoders.
- **Tool:** [`src/ggml_ppl/ppl_test.cpp`](../../src/ggml_ppl/ppl_test.cpp); its header gives the full method.

## Method

`ppl_test` computes perplexity the way llama.cpp's `llama-perplexity` does (`tools/perplexity/perplexity.cpp: perplexity`):

- The token stream is split into chunks of 512 tokens. Token 0 of each chunk is replaced by BOS when the model adds BOS.
- Only the second half of each chunk is scored: the logits at positions 256 to 510 predict the next token, 255 predictions per chunk.
- The uncertainty is computed from the variance of the per-token negative log-likelihood, and printed as `Final estimate: PPL = x +/- y`.

The two decoders are driven differently:

- **Stateful decoder (`DecoderRunner`):** driven through `InferRequest` directly, without a GenAI pipeline. GenAI's stateful `LLMPipeline` rejects `echo`, so it can't return a log probability for every prompt token. The decoder returns only the last row's logits. So each chunk is one infer for its first half, which runs through the `d64` prefill bucket (256 = 64 x 4, no padding), followed by one 1-token infer per scored position on `d1`. The KV written by both graphs feeds the scored positions. `ppl_test` computes the log-softmax in double precision.
- **Paged decoder (`PagedDecoderRunner`, `PAGED=1`):** each chunk is one request to GenAI's `ContinuousBatchingPipeline`, with `echo` set, `max_new_tokens` 0 and prefix caching off. With `echo`, GenAI asks the plugin for the logits of every prompt row (`sampled_tokens_indices`), and returns the log probability of each prompt token (`ContinuousBatchingImpl::_fill_prompt_log_probs`, in single precision). The prefill bucket is `d32_all`: the paged decoder needs every row's logits (`ALL_LOGITS=1`) and at most 32 rows per graph.

Both tools use the same token IDs. The IDs come from `llama-tokenize --ids --no-escape`, and for each model they were checked against the tokens `llama-perplexity` itself uses. `llama-perplexity --kl-divergence-base` writes those tokens at the start of its output file, before computing anything. `--no-escape` is required: without it, `llama-tokenize -f` turns a literal `\n` in the text into a newline, `llama-perplexity -f` does not, and the two token streams go out of step. A first run on another text without `--no-escape` showed a spurious difference of about 1% that came only from this.

## Configuration

| Item | Value |
| --- | --- |
| System | Windows, Intel Core Ultra 9 285K (8P+16E); Intel iGPU as `Vulkan1` (`uma: 1`), driver 32.0.101.9175 (`maxStorageBufferRange` 4294967292) |
| Models | 11 Q4_K_M GGUFs, listed in the results tables |
| Text | wikitext-2 test set (`wikitext-2-raw/wiki.test.raw`), first 20 chunks of 512 tokens (5100 scored tokens per model) |
| Graphs | Generator `20261130-a1dae8`, format `ov-cgraph-v2`, `n_kv=1024`: `d1`; `d64` for the stateful decoder (`GGML_KV_CAPACITY` 961); `d32_all` (`N_TOKENS=32`, `ALL_LOGITS=1`) for the paged decoder (`GGML_KV_CAPACITY` 992). Both capacities exceed the 512-token chunk. |
| Builds | OpenVINO `20261202-431f58`, GenAI `20261202-4827b1`, llama.cpp `20260904-64a155` (its `ggml/` equals the ggml `v0.23.0` the plugin uses) |
| llama.cpp | `llama-perplexity -c 512 --chunks 20`, with `--device none` (CPU) or `--device Vulkan1 -ngl 99` |
| GGML device, stateful | `ppl_test model.gguf d1.json ids.txt N_CHUNKS=20 GGML_BACKEND=<CPU or Vulkan1> GGML_BUCKETS=64:d64.json` |
| GGML device, paged | `ppl_test model.gguf d1.json ids.txt N_CHUNKS=20 PAGED=1 GGML_BACKEND=<CPU or Vulkan1> GGML_BUCKETS=32:d32_all.json` |

## Results

The GGML device is the OpenVINO GGML device. The stateful runs drive it through `InferRequest` directly, so they are not the GenAI + Vulkan path of [PERFORMANCE_NOTES.md](PERFORMANCE_NOTES.md). llama.cpp on the CPU uses the Vulkan build of llama.cpp with `--device none`.

Each comparison has two columns. **Total PPL diff** is the GGML device's total PPL divided by llama.cpp's on the same device, minus 1. **Largest per-chunk PPL diff** compares the PPL of each of the 20 chunks between the two (derived from the running values both tools print) and gives the largest absolute difference. For example, Llama-3.2-1B, stateful, on the CPU: 16.2029 / 16.2329 - 1 = -0.18%, and the chunk that differs most differs by 1.74%. As a reference for the size of device differences, llama.cpp's own `Vulkan1` and CPU results differ by -2.74% to +0.36% in total PPL and by 0.74% to 60.04% in the largest per-chunk PPL over these 11 models (0.74% to 5.34% without the gemma-4 models).

### Stateful decoder

| Model (Q4_K_M) | llama.cpp, CPU | GGML device, CPU | CPU: total PPL diff | CPU: largest per-chunk PPL diff | llama.cpp, `Vulkan1` | GGML device, `Vulkan1` | `Vulkan1`: total PPL diff | `Vulkan1`: largest per-chunk PPL diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct | 16.2329 ± 0.66337 | 16.2029 ± 0.66151 | -0.18% | 1.74% | 16.2188 ± 0.66305 | 16.2012 ± 0.66201 | -0.11% | 0.49% |
| Llama-3.1-8B-Instruct | 8.3889 ± 0.29246 | 8.3969 ± 0.29277 | +0.10% | 0.77% | 8.3776 ± 0.29231 | 8.3765 ± 0.29228 | -0.01% | 0.33% |
| Qwen3-4B | 18.4638 ± 0.96424 | 18.5081 ± 0.96859 | +0.24% | 2.91% | 18.4453 ± 0.96393 | 18.4149 ± 0.96170 | -0.16% | 0.84% |
| Phi-4-mini-instruct | 11.5131 ± 0.45344 | 11.4853 ± 0.45173 | -0.24% | 1.17% | 11.4425 ± 0.44961 | 11.4312 ± 0.44928 | -0.10% | 0.61% |
| Maincoder-1B | 17.8382 ± 0.74579 | 17.8805 ± 0.74800 | +0.24% | 1.03% | 17.8344 ± 0.74569 | 17.8204 ± 0.74501 | -0.08% | 0.41% |
| Nanbeige4.2-3B | 29.9773 ± 1.60804 | 29.5886 ± 1.57823 | -1.30% | 5.62% | 29.6746 ± 1.58640 | 29.6256 ± 1.58342 | -0.17% | 1.87% |
| gemma-4-E2B-it | 164.2336 ± 12.07368 | 164.2152 ± 12.07565 | -0.01% | 5.66% | 164.8198 ± 12.14070 | 165.2751 ± 12.19232 | +0.28% | 5.20% |
| gemma-4-E4B-it | 70.5853 ± 4.79131 | 69.9754 ± 4.74356 | -0.86% | 4.34% | 70.5108 ± 4.80563 | 70.6286 ± 4.81658 | +0.17% | 1.36% |
| gemma-4-12b-it | 603.2376 ± 47.23948 | 606.3812 ± 47.63107 | +0.52% | 53.53% | 586.6979 ± 45.82229 | 581.0215 ± 45.37719 | -0.97% | 13.14% |
| Qwen3.5-0.8B | 19.7808 ± 0.85397 | 19.8524 ± 0.85770 | +0.36% | 1.68% | 19.7839 ± 0.85481 | 19.7704 ± 0.85413 | -0.07% | 1.02% |
| Qwen3.5-4B | 10.1989 ± 0.39260 | 10.1946 ± 0.39205 | -0.04% | 2.48% | 10.2228 ± 0.39384 | 10.2071 ± 0.39289 | -0.15% | 1.13% |

### Paged decoder

The llama.cpp columns are the same runs as in the stateful table.

| Model (Q4_K_M) | llama.cpp, CPU | GGML device, CPU | CPU: total PPL diff | CPU: largest per-chunk PPL diff | llama.cpp, `Vulkan1` | GGML device, `Vulkan1` | `Vulkan1`: total PPL diff | `Vulkan1`: largest per-chunk PPL diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct | 16.2329 ± 0.66337 | 16.2141 ± 0.66190 | -0.12% | 1.05% | 16.2188 ± 0.66305 | 16.2104 ± 0.66263 | -0.05% | 0.27% |
| Llama-3.1-8B-Instruct | 8.3889 ± 0.29246 | 8.3945 ± 0.29266 | +0.07% | 0.97% | 8.3776 ± 0.29231 | 8.3725 ± 0.29213 | -0.06% | 0.52% |
| Qwen3-4B | 18.4638 ± 0.96424 | 18.4908 ± 0.96644 | +0.15% | 1.86% | 18.4453 ± 0.96393 | 18.4371 ± 0.96316 | -0.04% | 0.83% |
| Phi-4-mini-instruct | 11.5131 ± 0.45344 | 11.5091 ± 0.45300 | -0.03% | 1.30% | 11.4425 ± 0.44961 | 11.4444 ± 0.44974 | +0.02% | 0.32% |
| Maincoder-1B | 17.8382 ± 0.74579 | 17.8494 ± 0.74685 | +0.06% | 1.11% | 17.8344 ± 0.74569 | 17.8206 ± 0.74504 | -0.08% | 0.32% |
| Nanbeige4.2-3B | 29.9773 ± 1.60804 | 29.7426 ± 1.58928 | -0.78% | 4.77% | 29.6746 ± 1.58640 | 29.6707 ± 1.58581 | -0.01% | 0.80% |
| gemma-4-E2B-it | 164.2336 ± 12.07368 | 165.2475 ± 12.15629 | +0.62% | 7.98% | 164.8198 ± 12.14070 | 164.7480 ± 12.13717 | -0.04% | 2.94% |
| gemma-4-E4B-it | 70.5853 ± 4.79131 | 70.5604 ± 4.78999 | -0.04% | 4.05% | 70.5108 ± 4.80563 | 70.5970 ± 4.81295 | +0.12% | 0.66% |
| gemma-4-12b-it | 603.2376 ± 47.23948 | 608.0887 ± 47.88412 | +0.80% | 49.10% | 586.6979 ± 45.82229 | 587.3723 ± 45.91205 | +0.11% | 4.22% |
| Qwen3.5-0.8B | 19.7808 ± 0.85397 | **50.0102 ± 2.57637** | **+152.82%** | **384.86%** | 19.7839 ± 0.85481 | **50.9290 ± 2.63323** | **+157.43%** | **402.97%** |
| Qwen3.5-4B | 10.1989 ± 0.39260 | **42.8870 ± 2.31439** | **+320.51%** | **776.75%** | 10.2228 ± 0.39384 | **42.3666 ± 2.28347** | **+314.43%** | **783.87%** |

### Notes

- **Uncertainty:** The `±` value says how well the scored text represents the data set, not how far apart the two tools are. Both tools score the same tokens at the same positions, so their totals differ by much less than `±`.
- **Per-chunk differences** come from floating-point differences between kernels. llama.cpp shows the same size of difference between its own CPU and `Vulkan1` results, and between its default batch and `-b 1 -ub 1` (1.47% on Llama-3.2-1B on the CPU). On `Vulkan1`, the GGML device is closer to llama.cpp than on the CPU, with either decoder.
- **gemma-4 models:** Their PPL on this text is high for both tools (70 to 608), and their per-chunk values vary more between any two configurations, including llama.cpp's own CPU and `Vulkan1` results (up to 60.04% for gemma-4-12b). The high values are not specific to the GGML device.
- **Recurrent models, stateful:** The first half of each chunk fills the `d64` bucket exactly, so the Qwen3.5 runs also exercise the exact-fill prefill path of [N3](../../docs/GAP_ANALYSIS.md#3-new-gaps-found-by-testing). Their PPL matches llama.cpp.
- **Recurrent models, paged:** Both Qwen3.5 models give a wrong PPL on both devices, while the same models are correct on the stateful decoder, and every non-recurrent model is correct on the paged decoder. The fault is therefore in how the paged decoder handles recurrent models. `ppl_test` and GenAI reported no error. See [finding 21](../../docs/GAP_ANALYSIS_PERF.md#2-new-gaps-found-by-testing).
- **One llama.cpp failure:** The first llama.cpp `Vulkan1` run of gemma-4-E4B exited with `0xC0000409` after chunk 8, with no message. A rerun with the same command completed, and its result is in the tables.

### Prefill bucket A/B (Llama-3.2-1B, stateful)

The same model gives the same PPL with and without the `d64` bucket, so no padding or mask error shows in the bucket path:

| Configuration | PPL |
| --- | ---: |
| llama.cpp, CPU | 16.2329 ± 0.66337 |
| llama.cpp, CPU, `-b 1 -ub 1` | 16.2166 ± 0.66220 |
| GGML device, CPU, `d1` + `d64` | 16.2029 ± 0.66151 |
| GGML device, CPU, `d1` only | 16.2378 ± 0.66324 |

## Open items

- Locate why the paged decoder gives a wrong PPL for recurrent models ([finding 21](../../docs/GAP_ANALYSIS_PERF.md#2-new-gaps-found-by-testing)).
- Run more chunks (wikitext-2 test has 564 chunks of 512 tokens) if the PPL values themselves, rather than the comparison, are needed.
