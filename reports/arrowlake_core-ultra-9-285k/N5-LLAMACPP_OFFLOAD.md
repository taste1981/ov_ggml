# llama.cpp partial offload on the Intel iGPU, as data for the N5 CPU fallback, on Intel Core Ultra 9 285K (Arrow Lake)

[Gap N5](../../docs/GAP_ANALYSIS.md#3-new-gaps-found-by-testing) asks what the GGML device should do when the GPU cannot hold a model. Two options were considered: compile the whole model on the CPU backend (option A), or keep only the weights that do not fit on the CPU and the rest on the GPU, as llama.cpp's `-ngl` does (option B). This report measures what option B gives in llama.cpp on this machine's iGPU, and records the check of the option A implementation.

- **Decode:** On the iGPU (`Vulkan1`), Llama-3.1-8B decodes faster on the CPU (13.54 t/s with 8 threads, 16.74 t/s with 24) than fully offloaded (8.52 t/s). Partial offload falls between the two and gets slower with every layer moved to the iGPU (11.48, 9.69, 9.50 t/s at `-ngl` 8, 16, 24).
- **Prefill (512 tokens):** Full offload is fastest (117.64 t/s); pure CPU is slowest (62.07 t/s). With op offload on (llama.cpp's default), `-ngl 0` already reaches 97.93 t/s, because ggml sends batched matrix multiplications to the iGPU and uploads the weights for each one.
- **For N5:** On this machine, falling back to the CPU loses prefill speed and does not lose decode speed. Partial offload is not faster than both ends for either test. Option A was chosen.
- **Option A check:** With the iGPU's buffer limit forced below the weight size, `compile_model` with `GGML_BACKEND=Vulkan1` now prints a warning, compiles on the CPU, reports `GGML_BACKEND` = `CPU`, and gives the same perplexity as an explicit CPU run (17.4515 on 3 chunks).
- **Scope:** One model (Llama-3.1-8B Q4_K_M) on one integrated GPU. A discrete GPU, or the Arc 140V of the [Lunar Lake report](../lunarlake_core-ultra-7-268v/TEST_REPORT.md), may give a different balance.

## What `-ngl` and op offload do

The two settings decide different things: `-ngl` decides where the weights are, and op offload decides where some operations run.

- **`-ngl N`:** llama.cpp puts the last `N - 1` repeating layers and the output layer on the GPU, and the other layers on the CPU (`src/llama-model.cpp: llama_model::load_tensors`, `i_gpu_start = n_layer_all + 1 - n_gpu_layers`). The input layer (`token_embd`) always stays on the CPU. `-ngl 99` puts every layer on the GPU.
- **Weight placement drives operation placement:** ggml's scheduler runs an operation on the backend that holds its weight, when the weight buffer is marked `GGML_BACKEND_BUFFER_USAGE_WEIGHTS` (`ggml/src/ggml-backend.cpp: ggml_backend_sched_backend_id_from_cur`). llama.cpp marks it.
- **Op offload:** When that weight is in a CPU buffer, the scheduler still sends the operation to a GPU backend if the GPU backend's `offload_op` accepts it. ggml's Vulkan backend accepts operations whose batch size is at least 32 (`GGML_OP_OFFLOAD_MIN_BATCH`; for `MUL_MAT`, the batch size is the token count). The weight is then copied to the GPU each time the graph runs. So op offload changes prefill (512 tokens per graph) and not decode (1 token).
- **`-nopo 1`:** turns op offload off. Only `-ngl 0 -nopo 1` is a pure-CPU run.

The GGML device differs from llama.cpp here. It keeps every weight on the selected backend, does not mark the weight buffer, and creates its scheduler with `op_offload` false (`src/ggml_cgraph_loader/src/model_impl.hpp: GgmlModel::Impl::finalize`). A CPU fallback therefore runs entirely on the CPU, and corresponds to the `-nopo 1` column below.

## Configuration

| Item | Value |
| --- | --- |
| System | Windows, Intel Core Ultra 9 285K (8P+16E); Intel iGPU as `Vulkan1` (`uma: 1`), driver 32.0.101.9175 |
| Model | Meta-Llama-3.1-8B-Instruct Q4_K_M (4.58 GiB, 32 layers) |
| llama.cpp | `20260904-64a155` (its `ggml/` equals the ggml `v0.23.0` the plugin uses), Vulkan build |
| Benchmark | `llama-bench -dev Vulkan1 -p 512 -n 64 -r 3`; `-t 8` (P-cores) unless noted |

## Results

Throughput in tokens per second, mean ± standard deviation over 3 repetitions. `pp512` processes a 512-token prompt in one batch; `tg64` generates 64 tokens one at a time. Both start from an empty KV cache.

| Placement | `-ngl` | `pp512`, op offload on (default) | `pp512`, `-nopo 1` | `tg64` |
| --- | --: | --: | --: | --: |
| CPU | 0 | 97.93 ± 0.03 | **62.07 ± 0.16** | **13.54 ± 0.00** |
| 7 layers + output on the iGPU | 8 | 101.38 ± 0.01 | 67.18 ± 0.85 | 11.48 ± 0.00 |
| 15 layers + output on the iGPU | 16 | 105.93 ± 0.03 | 77.55 ± 0.35 | 9.69 ± 0.62 |
| 23 layers + output on the iGPU | 24 | 110.70 ± 0.03 | 92.32 ± 0.17 | 9.50 ± 0.00 |
| iGPU | 99 | **117.64 ± 0.03** | 117.61 ± 0.03 | 8.52 ± 0.02 |
| CPU, `-t 24` | 0 | 97.94 ± 0.03 | not run | **16.74 ± 0.07** |

### Notes

- **Decode on the iGPU is slower than on the CPU** for this model, and every layer moved to the iGPU slows it down. This matches the per-token cost seen on the Arc 140V in [gap N6](../../docs/GAP_ANALYSIS.md#3-new-gaps-found-by-testing). Its cause was not profiled here.
- **Op offload gives the CPU placement 1.58 times the pure-CPU prefill** (97.93 against 62.07 t/s), including the cost of uploading each layer's weights for each graph run.
- **Threads:** With all weights on the CPU, decode is 24% faster with 24 threads than with the 8 P-cores. [N4](../../docs/GAP_ANALYSIS.md#3-new-gaps-found-by-testing) found the opposite on Qwen3.5-0.8B and Gemma-4-E2B, where the P-cores alone were faster. The partial-offload rows were run with 8 threads only.

## Option A in the GGML device

Implemented in [ynimmaga/openvino #125](https://github.com/ynimmaga/openvino/pull/125) (commit `8356946`, based on `20261202-431f58`):

- The loader throws `ggml_cgraph_loader::OutOfMemory`, a subclass of `ov::Exception`, when it cannot allocate the weights, the KV caches and graph inputs, or the graph's compute buffer. The messages are unchanged except for the compute buffer, which used to say "graph allocation failed".
- `Plugin::compile_model` catches it, prints the message and "compiling <artifact> on the CPU backend instead" to `stderr`, and builds the runner again with `GGML_BACKEND=CPU`. Prefill buckets are part of the runner, so they move with it. The compiled model then reports `GGML_BACKEND` = `CPU`.
- With `GGML_BACKEND=CPU` requested, the exception is passed on unchanged.

Check, with `ppl_test` on Llama-3.2-1B-Instruct Q4_K_M (`d1` + `d8`, `n_kv` 512, wikitext-2 IDs, `N_CTX=256`, 3 chunks). `GGML_VK_FORCE_MAX_BUFFER_SIZE=100000000` makes ggml's Vulkan backend refuse any buffer above 100 MB, so the 800 MB weight buffer fails as it would on a GPU that is too small:

| Run | Reported backend | PPL |
| --- | --- | ---: |
| `GGML_BACKEND=CPU` | CPU | 17.4515 ± 2.76815 |
| `GGML_BACKEND=Vulkan1` | Vulkan1 | 17.4116 ± 2.76491 |
| `GGML_BACKEND=Vulkan1`, buffer limit forced | CPU, after `[GGML] not enough memory on Vulkan1 for the weights of …; compiling … on the CPU backend instead` | 17.4515 ± 2.76815 |

The fallback run gives the same PPL as the explicit CPU run, to the last digit.

## Method

```cmd
:: llama.cpp partial offload (Vulkan build of llama.cpp 64a155d24). Look at the pp512 and tg64 rows of each -ngl value.
llama-bench.exe -m Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf -dev Vulkan1 -ngl 0,8,16,24,99 -t 8 -p 512 -n 64 -r 3
:: Prefill with op offload off: the -ngl 0 row is the pure-CPU prefill.
llama-bench.exe -m Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf -dev Vulkan1 -ngl 0,8,16,24,99 -t 8 -p 512 -n 0 -r 3 -nopo 1
:: Pure CPU with all 24 cores.
llama-bench.exe -m Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf -dev Vulkan1 -ngl 0 -t 24 -p 512 -n 64 -r 3
```

```cmd
:: Option A check (OpenVINO built from ggml_plugin_n5, its bin\intel64\Release and GenAI's openvino_genai on PATH).
:: Each run prints "backend <name>" and "Final estimate: PPL = ...".
set "A=artifacts\Llama-3.2-1B-Instruct-Q4_K_M"
ppl_test.exe Llama-3.2-1B-Instruct-Q4_K_M.gguf %A%\d1.json ids.txt N_CTX=256 N_CHUNKS=3 GGML_BUCKETS=8:%A%\d8.json GGML_BACKEND=CPU
ppl_test.exe Llama-3.2-1B-Instruct-Q4_K_M.gguf %A%\d1.json ids.txt N_CTX=256 N_CHUNKS=3 GGML_BUCKETS=8:%A%\d8.json GGML_BACKEND=Vulkan1
:: Force the Vulkan allocation to fail: expect the "on the CPU backend instead" line, "backend CPU", and the CPU run's PPL.
set GGML_VK_FORCE_MAX_BUFFER_SIZE=100000000
ppl_test.exe Llama-3.2-1B-Instruct-Q4_K_M.gguf %A%\d1.json ids.txt N_CTX=256 N_CHUNKS=3 GGML_BUCKETS=8:%A%\d8.json GGML_BACKEND=Vulkan1
```

`ids.txt` holds the wikitext-2 token IDs, made as in the [N8 report](N8-PERPLEXITY.md#method).

## Open items

- Out of scope for N5, recorded as a residual of [L4](../../docs/GAP_ANALYSIS.md#2-the-reviews-findings-now): per-request runners allocate their own KV caches and compute buffers when `create_infer_request` is called, and that allocation can still fail with an error. The weights are already on the GPU then, so moving one request to the CPU would need a second copy of the weights. Only `compile_model` falls back.
- The CPU upload is registered under the CPU key, so a second artifact of the same GGUF (e.g. a VLM's second graph) tries the GPU again before falling back.
- `OutOfMemory` is header-only and not exported (`OV_GGML_CGRAPH_LOADER_API`). It is thrown in `openvino_ggml_cgraph_loader` and caught in `openvino_ggml_plugin`. This works on Windows. On Linux and macOS, with hidden visibility, the catch may not match the thrown type; the fallback then does not happen and `compile_model` throws the memory error as before. Only Windows was tested.
- Only the weight-allocation failure was exercised. The KV-cache and compute-buffer failures take the same path, but were not forced in a test.
- Repeat the `llama-bench` sweep on a discrete GPU and on the Arc 140V before using these numbers for them.
- Op offload for the CPU fallback (scheduler with the GPU backend, `op_offload` true, weights buffer marked) could recover part of the prefill gap. It only applies to buckets of 32 rows or more (`d64`, `d32_all`). Not measured.
