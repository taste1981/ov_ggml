# Building the GGML device that compiles .gguf files directly (Windows)

This guide builds the `ggml_gguf_runtime` branches of OpenVINO and OpenVINO GenAI. On these branches the `GGML` device compiles a `.gguf` directly. OpenVINO's GGUF frontend builds the model's graph, and the GGML plugin turns it into ggml graphs at compile time. llama.cpp, ggml-cgraph-generator and the dumped artifacts are not needed.

[BUILD.md](BUILD.md) still describes the artifact-based build of Yamini's `ggml_plugin` and `ggml_adapter` branches. The [design document](docs/gguf_runtime_design.pdf) ([HTML](docs/gguf_runtime_design.html)) explains the new architecture.

Tested configuration: Windows Server 2025, Visual Studio 2022 17.14 (MSVC 19.44), CMake 4.3.2, Git 2.47, Vulkan SDK 1.4.363.

## How the pieces fit

```
model.gguf ──► OpenVINO GenAI (ggml_gguf_runtime)   LLMPipeline("model.gguf", "GGML")
                 │  tokenizer and chat template from the .gguf
                 ▼
               OpenVINO (ggml_gguf_runtime)          core.compile_model("model.gguf", "GGML")
                 ├─ GGUF frontend: build_graph()     the model's graph, from the .gguf metadata
                 └─ GGML plugin                      emits ggml graphs, uploads the weights, runs them
                      ▼
                    ggml: CPU and Vulkan backends
```

The `.gguf` is the only input. Every other OpenVINO device keeps GenAI's usual GGUF path (frontend conversion to an OpenVINO model).

## 1. Prerequisites

The same as [BUILD.md](BUILD.md#1-prerequisites), which also explains installing the Vulkan SDK with or without admin rights:

| | |
| :-- | :-- |
| Visual Studio 2022 | the "Desktop development with C++" workload (MSVC v143, Windows SDK) |
| CMake 3.23 or later | CMake 4.x also needs `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` |
| Git for Windows | |
| Vulkan SDK | only for ggml's Vulkan backend (glslc, headers, `vulkan-1.lib`); `VULKAN_SDK` set and its `Bin` on `PATH` |

The disk space and build time match BUILD.md's OpenVINO and GenAI rows. There is no llama.cpp or generator to build. The commands below are for Command Prompt (cmd.exe) and use the root folder `C:\ov`.

## 2. Get the sources

| Repository | Branch | Tested at |
| :-- | :-- | :-- |
| OpenVINO | `ynimmaga/openvino` `ggml_gguf_runtime` (same branch on `taste1981/openvino`) | `ba94a8299cd` |
| GenAI | `ynimmaga/openvino.genai` `ggml_gguf_runtime` (same branch on `taste1981/openvino.genai`) | `2dba409` |

The OpenVINO branch carries two OpenVINO master merges (2026-12-08, 2026-12-15) and, on top, the GGUF-frontend builder for the GGML device (`build_graph()`), the Mellum2 router fix, chunked recurrent prefill, and the ggml v0.29.0 pin. The GenAI branch carries two master merges and the routing plus Qwen4 tokenizer commits on top.

```bat
mkdir C:\ov & cd /d C:\ov

git clone --filter=blob:none -b ggml_gguf_runtime https://github.com/ynimmaga/openvino.git
cd openvino
git submodule update --init --depth 1 src/plugins/auto/thirdparty/ipf src/plugins/intel_cpu/thirdparty/mlas ^
    src/plugins/intel_cpu/thirdparty/onednn src/plugins/intel_gpu/thirdparty/onednn_gpu ^
    src/plugins/intel_gpu/thirdparty/TernOCL thirdparty/gflags/gflags ^
    thirdparty/ittapi/ittapi thirdparty/json/nlohmann_json thirdparty/level_zero/level-zero thirdparty/ocl/cl_headers ^
    thirdparty/ocl/clhpp_headers thirdparty/ocl/icd_loader thirdparty/pugixml thirdparty/telemetry thirdparty/xbyak ^
    thirdparty/zlib/zlib
cd ..

git clone -b ggml_gguf_runtime https://github.com/ynimmaga/openvino.genai.git
git -C openvino.genai submodule update --init
```

The submodule list is the one BUILD.md uses: CPU, GPU, GGML and AUTO plugins, the IR and GGUF frontends, samples. The GGUF frontend needs no submodule of its own. Without the GPU plugin (`-DENABLE_INTEL_GPU=OFF` below), `onednn_gpu`, `TernOCL`, `ocl` and `level-zero` are not needed either.

**Updating an existing checkout** (for example after a master sync): re-run `git submodule update` — the merge bumps the onednn SHA — and rebuild the CPU plugin, the IR frontend and `openvino_c` in Release, not only the GGUF frontend and plugin. A stale CPU-plugin DLL fails to load against the new `openvino.dll` (error 127).

## 3. Build OpenVINO with the GGML plugin

Run this in a terminal where the Vulkan SDK is set up:

```bat
cmake -S openvino -B build\openvino -G "Visual Studio 17 2022" -A x64 ^
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_COMPILE_WARNING_AS_ERROR=OFF ^
    -DENABLE_GGML_PLUGIN=ON -DENABLE_GGML_VULKAN=ON ^
    -DENABLE_INTEL_GPU=ON -DENABLE_INTEL_NPU=OFF ^
    -DENABLE_OV_ONNX_FRONTEND=OFF -DENABLE_OV_PADDLE_FRONTEND=OFF -DENABLE_OV_TF_FRONTEND=OFF ^
    -DENABLE_OV_TF_LITE_FRONTEND=OFF -DENABLE_OV_PYTORCH_FRONTEND=OFF -DENABLE_OV_JAX_FRONTEND=OFF ^
    -DENABLE_PYTHON=OFF -DENABLE_JS=OFF -DENABLE_TESTS=OFF -DENABLE_SAMPLES=ON ^
    -DENABLE_AUTO=OFF -DENABLE_AUTO_BATCH=OFF -DENABLE_TEMPLATE=OFF -DENABLE_PROXY=OFF
cmake --build build\openvino --config Release -j 16
```

| Option | Effect |
| :-- | :-- |
| `ENABLE_GGML_PLUGIN=ON` | Builds the `GGML` device plugin and fetches ggml v0.29.0 (pinned deliberately) with two local patches (PTQ1_0 ternary type; `GGML_MAX_NAME` 64→128). ggml is linked statically into the plugin, with its symbols hidden. It replaces `ENABLE_GGML_CGRAPH_LOADER`, which no longer exists. |
| `ENABLE_OV_GGUF_FRONTEND` | Must stay `ON` (the default): the plugin takes the model's graph from the GGUF frontend, and configure stops with an error otherwise. |
| `ENABLE_GGML_VULKAN=ON` | ggml's Vulkan backend; needs `glslc`. With `OFF`, only ggml's CPU backend is built and no Vulkan SDK is needed. |
| `ENABLE_INTEL_GPU=ON` | OpenVINO's own GPU plugin, the baseline on Intel GPUs. Optional. |
| other frontends, Python, tests | Off for a smaller build. Neither the GGML device nor GenAI needs them. |

The binaries go to `openvino\bin\intel64\Release\` inside the source tree: `openvino.dll`, `openvino_gguf_frontend.dll`, `openvino_ggml_plugin.dll` (ggml inside), the CPU and GPU plugins, TBB, and the samples. There is no `openvino_ggml_cgraph_loader.dll` any more. Check the result with `openvino\bin\intel64\Release\hello_query_device.exe`, which should list `CPU`, `GGML` and, on a machine with an Intel GPU, `GPU`.

## 4. Build OpenVINO GenAI

GenAI builds directly against the OpenVINO build folder, with the same options as BUILD.md:

```bat
cmake -S openvino.genai -B build\genai -G "Visual Studio 17 2022" -A x64 ^
    -DOpenVINO_DIR=C:\ov\build\openvino ^
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_COMPILE_WARNING_AS_ERROR=OFF ^
    -DENABLE_PYTHON=OFF -DENABLE_JS=OFF -DENABLE_TESTS=OFF -DENABLE_TOOLS=OFF -DENABLE_SAMPLES=OFF ^
    -DENABLE_XGRAMMAR=OFF -DENABLE_MISAKI_CPP=OFF -DENABLE_GGUF=ON -DBUILD_TOKENIZERS=ON
cmake --build build\genai --config Release -j 16
```

Output: `build\genai\openvino_genai\openvino_genai.dll` and `openvino_tokenizers.dll`. GenAI needs no GGML option. Its `LLMPipeline` sends a `.gguf` to the device whenever the device is `GGML`.

## 5. Run

Put both binary folders on `PATH`:

```bat
set PATH=C:\ov\openvino\bin\intel64\Release;C:\ov\build\genai\openvino_genai;%PATH%
```

### GenAI's samples

Build the text-generation samples with this package's wrapper, as in [BUILD.md step 5](BUILD.md#5-build-the-samples), pointing `GENAI_SOURCE_DIR` at this GenAI checkout. `benchmark_genai` takes a device, so it runs on the `GGML` device unchanged:

```bat
benchmark_genai.exe -m model.gguf -d GGML -p "The capital of France is"
```

The sample passes a `SchedulerConfig`, so this runs GenAI's continuous batching on the device. The samples that hard-code the CPU (`greedy_causal_lm`, `chat_sample`) need their device string changed.

### ggml_llm

This package's driver (`src\ggml_llm`) builds as in BUILD.md step 5, against these builds:

```bat
cmake -S <package>\src\ggml_llm -B build\ggml_llm -G "Visual Studio 17 2022" -A x64 ^
    -DOpenVINO_DIR=C:\ov\build\openvino -DOpenVINOGenAI_DIR=C:\ov\build\genai
cmake --build build\ggml_llm --config Release

build\ggml_llm\Release\ggml_llm.exe model.gguf GGML "The capital of France is" 32 GGML_BACKEND=Vulkan0
```

It prints the text, then the load time, TTFT and TPOT. Add `GGML_PAGED=YES` for continuous batching, and the properties below as `KEY=value`. The same driver still runs artifacts (`ggml_llm model.gguf artifact.json …`) on a build of the artifact-based branches.

### Your own code

```cpp
#include <iostream>
#include "openvino/genai/llm_pipeline.hpp"

int main() {
    ov::genai::LLMPipeline pipe("model.gguf", "GGML", ov::AnyMap{{"GGML_BACKEND", "Vulkan0"}});
    std::string text = pipe.generate("The capital of France is", ov::genai::max_new_tokens(32));
    std::cout << text << "\n";
}
```

For continuous batching, pass a scheduler configuration instead: `ov::genai::LLMPipeline pipe("model.gguf", "GGML", ov::genai::scheduler_config(ov::genai::SchedulerConfig{}));`.

### Properties

| Property | Values | Default |
| :-- | :-- | :-- |
| `GGML_BACKEND` | `CPU`, `Vulkan0`, … (ggml device names) | the first GPU, then an integrated GPU, then the CPU |
| `GGML_CONTEXT_SIZE` | KV cache slots | the model's context length, at most 4096 |
| `GGML_PREFILL_BUCKETS` | token counts of the prefill graphs: `"64"`, `"16,64"`, or `""` for none | `64` |
| `GGML_PAGED` | `YES` for continuous batching | GenAI sets it when given a `SchedulerConfig` |

`GGML_WEIGHTS`, `GGML_BUCKETS` and `GGML_CROSS` belonged to the artifacts. They are removed, and passing one is an error. For debugging, `GGML_TRACE_EMIT=1` in the environment prints every ggml op the plugin emits, and `GGML_NO_KV_WINDOWS=1` turns off the smaller decode windows.

## 6. Differences from the artifact build

- **No llama.cpp, generator or artifacts.** BUILD.md step 6 and the `artifacts\` folder do not apply. Any context size and prefill bucket is a compile property.
- **Models:** the decoder architectures of OpenVINO's GGUF frontend, which cover all 35 models of the artifact set (34 validated models and gpt-oss-20b), plus qwen4exp (Qwen4-35B-A3B) from the 2026-12-09 commit: run it like any other model, e.g. `benchmark_genai.exe -m Qwen4-35B-A3B-Q4_K_M.gguf -d GGML -p "The capital of France is"`. Recurrent models prefill through whole-bucket chunks (bucket sizes halve down to 2), so a remainder decomposes into a few passes instead of one-token steps. Whisper, BERT-family encoders, Qwen-Image DiT and VLM projectors ran from dumped graphs and are not supported on this branch.
- **GPU memory:** the default context of up to 4096 slots needs room for its KV cache. On a 6 GB GPU the 8B models need a smaller `GGML_CONTEXT_SIZE`, and 512 fits every model that fits at all. The out-of-memory error names the slot count and this property.
- **Batching:** the default (stateful) pipeline runs one sequence; batches and beam search need continuous batching (`GGML_PAGED=YES`, or a `SchedulerConfig`).

## 7. Assembling a package

As in [BUILD.md step 7](BUILD.md#7-assembling-a-package-like-this-one), with `openvino_gguf_frontend.dll` and `openvino_ggml_plugin.dll` (ggml inside) in place of the loader DLL. The only DLL that must come from the system is `vulkan-1.dll`, which ships with the GPU driver.

## 8. Accuracy and performance tooling

Everything needed to replicate the accuracy and Panther Lake performance results
(`reports/ggml-device-accuracy-2026-12-15.md` and
`reports/pantherlake_core-ultra-x7-358h/GGML_vs_llamacpp_2026-12-15.md`) ships in this
package:

| Tool | Where | What it does |
| :-- | :-- | :-- |
| `perf_genai` | `src\ggml_requests\` (adds to the `ggml_requests` project above) | the Panther Lake driver: GenAI `LLMPipeline(model.gguf, "GGML")` with GenAI perf metrics, 1 warm-up + N measured runs, medians |
| `perf_ggml` / `dump_ggml` | `src\ggml_requests\` | raw-plugin perf driver; per-position logits dump for the KLD checks |
| `dump_llamacpp` | `src\llamacpp_dump\` (its own CMake project against a llama.cpp build tree) | llama.cpp logits dump: whole-corpus batch or per-token; see `scripts\accuracy\README.md` |
| qwen4exp test patch | `src\llamacpp_dump\qwen4exp_test_patch.diff` | llama.cpp test-infra only: qwen4 tokenizer pre-type + unfused hyper-connections for the Qwen4-35B-A3B A/B |
| accuracy scripts | `scripts\accuracy\` | `kld_compare.py` / `kld_sweep.py` (KLD + PPL + same-top), `level1_sweep.py` (greedy sweep vs `llama-cli`), `make_corpus.py` (wikitext-2-raw download) — build/run recipes in `scripts\accuracy\README.md` |
| benchmark package | `benchmark\pantherlake_2026_12_15\` | the 2-stack prefill/decode comparison: `README.md` (methodology), `scripts\run_all.bat`, `scripts\collect.py`, the prompt texts, and the package-assembly list |

The reference llama.cpp tree for all comparisons is `dd6b945be` — its vendored ggml is
exactly 0.29.0, the same release the GGML device pins. Build `llama-cli` and `llama-bench`
from it (Vulkan backend for the package, CPU is enough for the accuracy runs).

## Windows notes

The [notes in BUILD.md](BUILD.md#windows-notes) apply unchanged: CRLF patch files, OpenMP, several Visual Studio installations, ICU, and re-running configure.
