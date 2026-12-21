# Offline graph generator + GGML/Vulkan: KLD vs llama.cpp at 512–32K context — 2026-12-21

**Status: interim.** This covers 11 models in Batch mode at five context lengths
(512, 4K, 8K, 16K, 32K) and in Step mode (per-token decode) at 512. Step mode at 4K and
longer, and the b1024 bucket check, are still to run.

This report measures how far each path's next-token distribution is from llama.cpp's.
The reference is llama.cpp + Vulkan on the same GGUF and the same GPU. All five lengths
ran on one machine between 2026-12-17 and 2026-12-21.

## Summary

- **Paths 3 and 5 (offline-exported GGML graphs) match llama.cpp at the measurement
  floor for 7 of 11 models at every length (Batch).** Mean KLD is 0.000000, P99 ≤ 4e-5,
  max ≤ 7e-5, and PPL ratio is 1.0000. This equals the reference compared with itself.
- **At 512, all 11 models are at the floor in Batch mode, gemma-4 included.**
  gemma-4-12b is the only one slightly above it (Mean 0.000001, max 0.0012, same-top
  100 %).
- **Paths 3 and 5 give identical Batch numbers in all 55 (model, length) cells.**
  Stateful and paged graphs produce the same distribution as each other. In Step mode
  they differ slightly (see [512 tier](#results-512-tier-batch-and-step)).
- **Step mode at 512: paths 3 and 5 are at or below llama.cpp's own Step-vs-Batch
  difference for 10 of 11 models.** The exception is Qwen3-4B, where a few outlier
  positions (max 2.0 / 4.0) raise the mean; its median is still lower than llama.cpp's.
- **Phi-4-mini differs only at 4K** (Mean KLD 0.103, same-top 85.9 %). At 512 and at 8K
  and longer it is at the floor. The model switches RoPE factor tables at 4096 tokens,
  and the graph and the reference fall on different sides of that boundary at 4K (see
  [Phi-4-mini at 4K](#phi-4-mini-at-4k)).
- **The three gemma-4 models show a non-zero difference from 4K on, but not at 512.**
  From 4K to 32K, Mean KLD is about 0.006 (E2B), 0.003 (E4B) and 0.18–0.25 (12B), and
  it does not grow with length.
- **Path 4 (GenAI + OpenVINO GPU, legacy GGUF reader) loads only 3 of 11 models.**
  For the two Llama models the error grows with length (Llama-3.2-1B: 0.056 at 512,
  0.096 at 4K, 5.53 at 32K). Qwen3-4B is 0.063 at 512 and about 0.03 from 4K to 32K.
  The legacy reader ignores `rope_freqs.weight`, which both Llama GGUFs contain and
  Qwen3-4B does not.

| model | paths 3 / 5, Batch, 512–32K | path 4, 512 → 32K |
| --- | --- | --- |
| Llama-3.2-1B, Llama-3.1-8B, Qwen3-4B | floor | rises (Llama) / 0.06 → 0.03 (Qwen3) |
| Qwen3.5-0.8B, Qwen3.5-4B, Maincoder-1B, Nanbeige4.2-3B | floor | load fails |
| Phi-4-mini | 0.103 at 4K, floor at 512 and 8K+ | load fails |
| gemma-4-E2B / E4B / 12B | floor at 512; 0.006 / 0.003 / ~0.2 at 4K–32K | load fails |

## Platform and versions

| item | value |
| --- | --- |
| Machine | Core Ultra 9 285K (Arrow Lake), integrated Intel Graphics |
| Driver | Intel(R) Graphics 32.0.101.9175 (2026-11-04) |
| Device names | llama.cpp and GGML plugin: `Vulkan1`; OpenVINO: `GPU.0` |
| Reference | llama.cpp `dd6b945be` (2026-11-12), vendored ggml 0.29.0 |
| Offline graph generator | `192136` (2026-12-17), `dump_cgraph.exe` built against the llama.cpp tree above (ggml 0.29.0) |
| OpenVINO (GGML plugin + cgraph loader) | `0a4605` (2026-12-17) |
| OpenVINO GenAI | `fb384b` (2026-12-10) |

The machine also has an RTX 5090 (`Vulkan0`). It was not used.

## Paths

| path | what runs | graph source |
| --- | --- | --- |
| 1 | llama.cpp + Vulkan (`llama-perplexity`) | llama.cpp builds the graph at run time |
| 3 | GenAI + GGML plugin + Vulkan, stateful | offline-exported GGML graphs, bucket b1 + 512, all-logits |
| 4 | GenAI + OpenVINO GPU, SDPA | GenAI legacy GGUF reader (`gguf_reader = LEGACY`) |
| 5 | GenAI + GGML plugin + Vulkan, paged | offline-exported GGML graphs, bucket b1 + 32, all-logits |

Path 1 compared with its own reference file is the measurement floor. The reference
stores log-probs in 16 bits, so the floor is about 5e-5 per position, not zero.

This differs from [../ggml-device-accuracy-2026-12-15.md](../ggml-device-accuracy-2026-12-15.md),
which builds the graph online through the GGUF frontend and runs on CPU.

## Method

- **Text:** wikitext-2 `wiki.test.raw`. Every path scores the same token ids
  (teacher forcing), so the model never generates freely.
- **Scoring:** each chunk starts from an empty state. Only positions `x/2` to `x-2` are
  scored, following `llama-perplexity`. A 4K result therefore covers roughly the
  2K–4K range of context.
- **Reference:** `llama-perplexity --device Vulkan1 -ngl 99 -fa on -ctk f16 -ctv f16`,
  with default `-b 2048 -ub 512`. gemma-4 models add `--swa-full`, and their exported
  graphs use full-size SWA caches to match.
- **Batch mode:** paths 3, 4 and 5 feed each chunk in segments of at most 512 tokens.
  Path 5 splits segments further into its 32-row graphs.
- **Step mode** (512 tier only): every path, including llama.cpp (`llama-perplexity -b 1`),
  feeds one token per infer. It is still compared with the Batch reference, so
  llama.cpp Step is not zero. Its value is the Step-vs-Batch difference on ggml Vulkan
  and is the baseline for the other Step rows.
- **KLD** is in nats per position: Σ p_ref · (log p_ref − log p_test), with llama.cpp's
  −16 log-prob cutoff. `±` is the standard error of the mean (SEM), not the standard
  deviation. Convert with SD = SEM · sqrt(N − 1).

| tier | `-x` (chunk length) | chunks | scored positions | graph `n_kv` (paths 3 / 5) |
| --- | ---: | ---: | ---: | ---: |
| 512 | 512 | 20 | 5,100 | 1,024 |
| 4K | 4096 | 4 | 8,188 | 8,192 |
| 8K | 8192 | 2 | 8,190 | 16,384 |
| 16K | 16384 | 1 | 8,191 | 32,768 |
| 32K | 32768 | 1 | 16,383 | 33,280 |

The tiers use different text. 16K and 32K have one chunk each. Differences between
tiers are therefore not caused by length alone.

### Commands

Run from the `llama-work-note` repository root on this machine. The script defaults to
`Vulkan1` / `GPU.0`. Each command runs all 11 models in
`scripts/summarize/model_config.json` and writes
`results/compare-kld/_batch/<task>/summary-*.md`.

```powershell
# Enter the repository root; the self-test should print "self-test ok".
Set-Location 'D:\workspace\llama-work-note' -ErrorAction Stop
python -I .\scripts\summarize\compare_kld.py --self-test

# 512: 20 chunks, default n_kv 1024, Batch and Step. Each model gets 4 Batch + 4 Step rows.
python -I .\scripts\summarize\compare_kld.py -b 512 -L both --ggml-mode both --reader-mode both --paged-mode both -T ggml029-kld-both-512

# 4K: 4 chunks, n_kv 8192. Each model gets one row per path.
python -I .\scripts\summarize\compare_kld.py -b 512 -c 8192 -x 4096 -T ggml029-kld-batch-4096

# 8K: 2 chunks, n_kv 16384.
python -I .\scripts\summarize\compare_kld.py -b 512 -c 16384 -x 8192 -T ggml029-kld-batch-8192

# 16K: 1 chunk, n_kv 32768.
python -I .\scripts\summarize\compare_kld.py -b 512 -c 32768 -x 16384 -T ggml029-kld-batch-16384

# 32K: 1 chunk, n_kv 33280.
python -I .\scripts\summarize\compare_kld.py -b 512 -c 33280 -x 32768 -T ggml029-kld-batch-32768
```

## Results: 512 tier (Batch and Step)

20 chunks of 512 tokens, graph `n_kv` 1024 for paths 3 and 5. Each cell is
Mean KLD ± SEM; P99 / Max; same top token (%); PPL ratio = PPL(path) / PPL(path 1 Batch).

### Batch

Paths 1, 3 and 5 give the same numbers for every model except gemma-4-12b, so one column
covers them.

| model | paths 1 / 3 / 5: Mean ± SEM | P99 / Max | same top / PPL ratio | path 4: Mean ± SEM | P99 / Max | same top / PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct | 0.000000 ± 0.000000 | 0.000034 / 0.000058 | 100.000 / 1.0000 | 0.055574 ± 0.001039 | 0.343927 / 1.657301 | 87.706 / 1.0618 |
| Meta-Llama-3.1-8B-Instruct | 0.000000 ± 0.000000 | 0.000036 / 0.000052 | 99.980 / 1.0000 | 0.029306 ± 0.001104 | 0.314043 / 2.376894 | 91.765 / 1.0279 |
| Qwen3-4B | 0.000000 ± 0.000000 | 0.000039 / 0.000057 | 100.000 / 1.0000 | 0.063168 ± 0.010112 | 0.568836 / 35.268120 | 91.686 / 1.0404 |
| Qwen3.5-0.8B | 0.000000 ± 0.000000 | 0.000034 / 0.000063 | 100.000 / 1.0000 | load fail | | |
| Qwen3.5-4B | 0.000000 ± 0.000000 | 0.000037 / 0.000053 | 100.000 / 1.0000 | load fail | | |
| Phi-4-mini-instruct | 0.000000 ± 0.000000 | 0.000035 / 0.000065 | 100.000 / 1.0000 | load fail | | |
| Maincoder-1B | 0.000000 ± 0.000000 | 0.000035 / 0.000057 | 100.000 / 1.0000 | load fail | | |
| Nanbeige4.2-3B | 0.000000 ± 0.000000 | 0.000040 / 0.000062 | 100.000 / 1.0000 | load fail | | |
| gemma-4-E2B-it | 0.000000 ± 0.000000 | 0.000040 / 0.000058 | 100.000 / 1.0000 | load fail | | |
| gemma-4-E4B-it | 0.000000 ± 0.000000 | 0.000038 / 0.000056 | 100.000 / 1.0000 | load fail | | |
| gemma-4-12b-it, path 1 | 0.000000 ± 0.000000 | 0.000037 / 0.000066 | 100.000 / 1.0000 | load fail | | |
| gemma-4-12b-it, paths 3 / 5 | 0.000001 ± 0.000000 | 0.000042 / 0.001157 | 100.000 / 1.0000 | | | |

Path 4 load failures at 512 give the same errors as at the other lengths
(see [Load failures](#load-failures)).

### Step (one token per infer)

Path 1 Step is llama.cpp's own Step-vs-Batch difference; compare the other rows with it.

| model | path 1 (llama.cpp) | path 3 (stateful) | path 5 (paged) | path 4 (OpenVINO GPU) |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct | 0.000569 ± 0.000013 | 0.000394 ± 0.000008 | 0.000394 ± 0.000008 | 0.055139 ± 0.001024 |
| Meta-Llama-3.1-8B-Instruct | 0.000341 ± 0.000010 | 0.000288 ± 0.000007 | 0.000288 ± 0.000007 | 0.028864 ± 0.001113 |
| Qwen3-4B | 0.000951 ± 0.000094 | **0.001213 ± 0.000411** | **0.001605 ± 0.000789** | 0.063314 ± 0.010345 |
| Qwen3.5-0.8B | 0.000783 ± 0.000017 | 0.000783 ± 0.000017 | 0.000707 ± 0.000018 | load fail |
| Qwen3.5-4B | 0.000893 ± 0.000188 | 0.000890 ± 0.000185 | 0.000889 ± 0.000335 | load fail |
| Phi-4-mini-instruct | 0.001031 ± 0.000019 | 0.000919 ± 0.000017 | 0.000919 ± 0.000017 | load fail |
| Maincoder-1B | 0.000406 ± 0.000007 | 0.000370 ± 0.000005 | 0.000370 ± 0.000005 | load fail |
| Nanbeige4.2-3B | 0.004388 ± 0.000193 | 0.003217 ± 0.000149 | 0.003195 ± 0.000144 | load fail |
| gemma-4-E2B-it | 0.004726 ± 0.000186 | 0.003759 ± 0.000141 | 0.003759 ± 0.000141 | load fail |
| gemma-4-E4B-it | 0.002839 ± 0.000239 | 0.002186 ± 0.000143 | 0.002187 ± 0.000142 | load fail |
| gemma-4-12b-it | 0.214145 ± 0.011912 | 0.086848 ± 0.008416 | 0.085602 ± 0.008358 | load fail |

P99 / Max for Step:

| model | path 1 | path 3 | path 5 | path 4 |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct | 0.004704 / 0.017218 | 0.002596 / 0.009780 | 0.002594 / 0.009930 | 0.351570 / 1.623170 |
| Meta-Llama-3.1-8B-Instruct | 0.002534 / 0.021165 | 0.002133 / 0.017670 | 0.002103 / 0.017443 | 0.310838 / 2.445037 |
| Qwen3-4B | 0.009213 / 0.410941 | 0.007935 / **2.001753** | 0.008070 / **3.971865** | 0.550647 / 36.222458 |
| Qwen3.5-0.8B | 0.004310 / 0.044223 | 0.004297 / 0.043961 | 0.003827 / 0.056320 | load fail |
| Qwen3.5-4B | 0.005402 / 0.716855 | 0.005400 / 0.687708 | 0.004287 / 1.691977 | load fail |
| Phi-4-mini-instruct | 0.006227 / 0.028115 | 0.005336 / 0.027118 | 0.005221 / 0.027928 | load fail |
| Maincoder-1B | 0.001527 / 0.027018 | 0.001413 / 0.007891 | 0.001393 / 0.007960 | load fail |
| Nanbeige4.2-3B | 0.038513 / 0.609189 | 0.023776 / 0.512103 | 0.023808 / 0.515070 | load fail |
| gemma-4-E2B-it | 0.054458 / 0.369863 | 0.043875 / 0.226315 | 0.043875 / 0.226315 | load fail |
| gemma-4-E4B-it | 0.024524 / 0.891734 | 0.020204 / 0.320261 | 0.019919 / 0.326611 | load fail |
| gemma-4-12b-it | 4.053041 / 16.397438 | 1.850623 / 16.123466 | 1.851496 / 16.171425 | load fail |

Same top token (%) / PPL ratio for Step:

| model | path 1 | path 3 | path 5 | path 4 |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct | 98.627 / 0.9998 | 98.804 / 0.9997 | 98.804 / 0.9997 | 87.686 / 1.0608 |
| Meta-Llama-3.1-8B-Instruct | 99.118 / 1.0000 | 99.235 / 1.0002 | 99.176 / 1.0002 | 91.843 / 1.0262 |
| Qwen3-4B | 98.529 / 0.9977 | 98.745 / 0.9978 | 98.765 / 0.9978 | 91.824 / 1.0455 |
| Qwen3.5-0.8B | 98.275 / 1.0005 | 98.294 / 1.0005 | 98.392 / 1.0003 | load fail |
| Qwen3.5-4B | 98.451 / 1.0007 | 98.451 / 1.0007 | 98.725 / 0.9985 | load fail |
| Phi-4-mini-instruct | 98.137 / 0.9977 | 98.255 / 0.9985 | 98.255 / 0.9985 | load fail |
| Maincoder-1B | 98.725 / 0.9996 | 98.725 / 0.9995 | 98.706 / 0.9995 | load fail |
| Nanbeige4.2-3B | 96.431 / 0.9989 | 97.157 / 0.9976 | 97.216 / 0.9976 | load fail |
| gemma-4-E2B-it | 96.922 / 1.0042 | 97.157 / 1.0020 | 97.157 / 1.0020 | load fail |
| gemma-4-E4B-it | 97.824 / 1.0037 | 98.137 / 1.0015 | 98.039 / 1.0014 | load fail |
| gemma-4-12b-it | 87.118 / 0.9945 | 92.098 / 1.0014 | 92.196 / 0.9998 | load fail |

What the 512 data shows:

- **Batch:** paths 3 and 5 equal path 1 for 10 of 11 models. gemma-4-12b is above the
  floor only in the tail (P99.9 0.000173, max 0.0012 against 0.000050 / 0.000066 for
  path 1).
- **Step, paths 3 and 5 against path 1:** Mean KLD is equal or lower for 10 of 11
  models. Qwen3-4B is higher in the mean only. Its median (0.000216 / 0.000217) and P99
  are below path 1 (median 0.000265), and the excess comes from a few positions with
  KLD 2.0 (path 3) and 4.0 (path 5).
- **Step, path 3 against path 5:** unlike Batch, the two are not identical. The
  differences are small except in the max column (Qwen3-4B 2.0 vs 4.0, Qwen3.5-4B 0.69
  vs 1.69).
- **gemma-4-12b Step:** llama.cpp itself has Mean KLD 0.214 and same-top 87.1 % between
  its Step and Batch runs. Paths 3 and 5 are at 0.086, less than half of that.
- **Path 4:** Step and Batch differ by less than 2 % in Mean KLD for all three models.
  The path 4 difference against llama.cpp is not caused by the Batch feed.

## Results: paths 3 and 5, 4K–32K (Batch)

Paths 3 and 5 are identical in every cell, so one table covers both.

### Mean KLD (± SEM)

| model | 4K | 8K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Meta-Llama-3.1-8B-Instruct | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Qwen3-4B | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Qwen3.5-0.8B | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Qwen3.5-4B | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Phi-4-mini-instruct | **0.102564 ± 0.002261** | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Maincoder-1B | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Nanbeige4.2-3B | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| gemma-4-E2B-it | 0.005838 ± 0.000407 | 0.005619 ± 0.000233 | 0.006024 ± 0.000289 | 0.005869 ± 0.000238 |
| gemma-4-E4B-it | 0.002980 ± 0.000198 | 0.002984 ± 0.000287 | 0.003990 ± 0.000617 | 0.002793 ± 0.000235 |
| gemma-4-12b-it | 0.187087 ± 0.008831 | 0.193164 ± 0.009089 | 0.249621 ± 0.011286 | 0.182916 ± 0.006736 |

Values printed as `-0.000000` in the raw logs are shown as `0.000000`.

### P99 / Max KLD

| model | 4K | 8K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct | 0.000033 / 0.000068 | 0.000033 / 0.000058 | 0.000033 / 0.000055 | 0.000033 / 0.000057 |
| Meta-Llama-3.1-8B-Instruct | 0.000037 / 0.000069 | 0.000037 / 0.000064 | 0.000038 / 0.000063 | 0.000037 / 0.000065 |
| Qwen3-4B | 0.000037 / 0.000055 | 0.000039 / 0.000062 | 0.000038 / 0.000063 | 0.000037 / 0.000063 |
| Qwen3.5-0.8B | 0.000035 / 0.000059 | 0.000037 / 0.000058 | 0.000037 / 0.000060 | 0.000036 / 0.000064 |
| Qwen3.5-4B | 0.000037 / 0.000057 | 0.000035 / 0.000055 | 0.000039 / 0.000066 | 0.000038 / 0.000061 |
| Phi-4-mini-instruct | **0.941258 / 5.094635** | 0.000036 / 0.000060 | 0.000036 / 0.000055 | 0.000036 / 0.000061 |
| Maincoder-1B | 0.000032 / 0.000069 | 0.000027 / 0.000050 | 0.000022 / 0.000052 | 0.000018 / 0.000057 |
| Nanbeige4.2-3B | 0.000038 / 0.000058 | 0.000038 / 0.000060 | 0.000039 / 0.000058 | 0.000040 / 0.000060 |
| gemma-4-E2B-it | 0.073879 / 2.842206 | 0.063733 / 0.972459 | 0.078600 / 1.115932 | 0.065204 / 2.899723 |
| gemma-4-E4B-it | 0.031132 / 1.047198 | 0.032389 / 1.958462 | 0.029069 / 3.037597 | 0.025889 / 2.846538 |
| gemma-4-12b-it | 3.712455 / 21.463955 | 4.246471 / 16.041039 | 5.205623 / 20.637880 | 3.810675 / 19.011358 |

### Same top token (%) and PPL ratio

PPL ratio = PPL(path) / PPL(path 1 batch), from the same run.

| model | 4K | 8K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct | 100.000 / 1.0000 | 100.000 / 1.0000 | 99.988 / 1.0000 | 100.000 / 1.0000 |
| Meta-Llama-3.1-8B-Instruct | 100.000 / 1.0000 | 100.000 / 1.0000 | 100.000 / 1.0000 | 100.000 / 1.0000 |
| Qwen3-4B | 99.976 / 1.0000 | 100.000 / 1.0000 | 100.000 / 1.0000 | 99.994 / 1.0000 |
| Qwen3.5-0.8B | 100.000 / 1.0000 | 99.976 / 1.0000 | 100.000 / 1.0000 | 100.000 / 1.0000 |
| Qwen3.5-4B | 99.988 / 1.0000 | 100.000 / 1.0000 | 100.000 / 1.0000 | 100.000 / 1.0000 |
| Phi-4-mini-instruct | **85.857 / 1.0258** | 100.000 / 1.0000 | 99.988 / 1.0000 | 100.000 / 1.0000 |
| Maincoder-1B | 100.000 / 1.0000 | 99.976 / 1.0000 | 99.976 / 1.0000 | 100.000 / 1.0000 |
| Nanbeige4.2-3B | 99.988 / 1.0000 | 100.000 / 1.0000 | 99.988 / 1.0000 | 100.000 / 1.0000 |
| gemma-4-E2B-it | 97.203 / 1.0005 | 97.375 / 1.0020 | 97.461 / 0.9989 | 97.412 / 1.0011 |
| gemma-4-E4B-it | 97.838 / 0.9993 | 98.217 / 0.9991 | 98.181 / 1.0005 | 98.089 / 0.9970 |
| gemma-4-12b-it | 86.456 / 1.0154 | 87.363 / 0.9963 | 85.179 / 0.9874 | 87.194 / 1.0013 |

A same-top rate below 100 % at the floor (for example 99.976 %) comes from near-ties
in the 16-bit reference, not from a real difference.

## Results: path 4 (GenAI + OpenVINO GPU, legacy reader), 4K–32K (Batch)

`load fail` marks a model the legacy reader could not load; see [Load failures](#load-failures).

### Mean KLD (± SEM)

| model | 4K | 8K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct | 0.095660 ± 0.001843 | 0.126811 ± 0.002610 | **2.446858 ± 0.028391** | **5.532179 ± 0.023554** |
| Meta-Llama-3.1-8B-Instruct | 0.037793 ± 0.000810 | 0.045814 ± 0.001048 | 0.095224 ± 0.002220 | **0.568241 ± 0.005594** |
| Qwen3-4B | 0.036780 ± 0.001574 | 0.035412 ± 0.001600 | 0.034080 ± 0.001492 | 0.029518 ± 0.000551 |
| Qwen3.5-0.8B | load fail | load fail | load fail | load fail |
| Qwen3.5-4B | load fail | load fail | load fail | load fail |
| Phi-4-mini-instruct | load fail | load fail | load fail | load fail |
| Maincoder-1B | load fail | load fail | load fail | load fail |
| Nanbeige4.2-3B | load fail | load fail | load fail | load fail |
| gemma-4-E2B-it | load fail | load fail | load fail | load fail |
| gemma-4-E4B-it | load fail | load fail | load fail | load fail |
| gemma-4-12b-it | load fail | load fail | load fail | load fail |

### P99 / Max KLD

| model | 4K | 8K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct | 0.635400 / 9.982841 | 0.845871 / 10.816836 | **10.556627 / 14.474853** | **14.342609 / 18.809570** |
| Meta-Llama-3.1-8B-Instruct | 0.308045 / 1.321368 | 0.391217 / 3.648010 | 0.913303 / 5.128232 | **3.556805 / 9.762333** |
| Qwen3-4B | 0.447887 / 7.471618 | 0.435618 / 6.777542 | 0.454518 / 4.728038 | 0.287773 / 2.515442 |
| Qwen3.5-0.8B | load fail | load fail | load fail | load fail |
| Qwen3.5-4B | load fail | load fail | load fail | load fail |
| Phi-4-mini-instruct | load fail | load fail | load fail | load fail |
| Maincoder-1B | load fail | load fail | load fail | load fail |
| Nanbeige4.2-3B | load fail | load fail | load fail | load fail |
| gemma-4-E2B-it | load fail | load fail | load fail | load fail |
| gemma-4-E4B-it | load fail | load fail | load fail | load fail |
| gemma-4-12b-it | load fail | load fail | load fail | load fail |

### Same top token (%) and PPL ratio

| model | 4K | 8K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct | 84.331 / 1.0510 | 82.698 / 1.0696 | **41.228 / 11.9721** | **6.073 / 247.4835** |
| Meta-Llama-3.1-8B-Instruct | 91.597 / 1.0369 | 91.087 / 1.0455 | 88.084 / 1.1132 | **68.150 / 1.8430** |
| Qwen3-4B | 93.039 / 1.0220 | 92.943 / 1.0312 | 93.566 / 1.0385 | 92.999 / 1.0374 |
| Qwen3.5-0.8B | load fail | load fail | load fail | load fail |
| Qwen3.5-4B | load fail | load fail | load fail | load fail |
| Phi-4-mini-instruct | load fail | load fail | load fail | load fail |
| Maincoder-1B | load fail | load fail | load fail | load fail |
| Nanbeige4.2-3B | load fail | load fail | load fail | load fail |
| gemma-4-E2B-it | load fail | load fail | load fail | load fail |
| gemma-4-E4B-it | load fail | load fail | load fail | load fail |
| gemma-4-12b-it | load fail | load fail | load fail | load fail |

### Load failures

The same error occurs at all five lengths and in Step mode. These are load failures,
not accuracy data.

| model | error |
| --- | --- |
| Qwen3.5-0.8B, Qwen3.5-4B, Phi-4-mini, gemma-4-E2B, gemma-4-E4B | `Check 'data != nullptr' failed at src\cpp\src\gguf_utils\gguf.cpp:84: [load_gguf] gguf_tensor_to_f16 failed` |
| Maincoder-1B, Nanbeige4.2-3B | `Check 'model_arch == "llama" \|\| model_arch == "qwen2" \|\| model_arch == "qwen3"' failed at src\cpp\src\gguf_utils\gguf_modeling.cpp:173` |
| gemma-4-12b | `invalid unordered_map<K, T> key` |

## Observations

### Phi-4-mini at 4K

Phi-4-mini has `phi3.rope.scaling.original_context_length = 4096` and two RoPE factor
tensors, `rope_factors_short` and `rope_factors_long`. llama.cpp picks the table from the
context size (`src/llama-model.cpp: llama_model::get_rope_factors`): long when
`n_ctx_seq > n_ctx_orig_yarn`, short otherwise.

- The reference runs with `n_ctx = 4096`, which is not greater than 4096, so it uses the
  short table.
- The exported graph has `n_kv = 8192`, so it uses the long table, assuming the generator
  sets the context to `n_kv`.
- At 8K and longer, both sides exceed 4096 and use the long table. KLD is at the floor.
- An earlier run with ggml 0.23.0 and `n_kv = 4608` (also above 4096) gave the same
  Mean KLD at 4K (0.1028).

This explanation comes from reading the code and matching it with the data. It has not
been checked by a direct A/B run (see Open questions).

### Path 4 and `rope_freqs.weight`

The GenAI code comment in `src/cpp/src/gguf_utils/gguf_modeling.cpp: create_from_gguf`
says the legacy reader "ignores some metadata (e.g. rope_freqs.weight)".
Llama-3.2-1B and Llama-3.1-8B both contain `rope_freqs.weight` (Llama-3 RoPE scaling).
Qwen3-4B does not.

- The two Llama models degrade as context grows. Llama-3.2-1B reaches PPL ratio 247 at 32K.
- Qwen3-4B stays at about 0.03 Mean KLD from 4K to 32K.

This matches the code comment but has not been checked by an A/B run. Qwen3-4B is at
about 0.03 from 4K to 32K and 0.063 at 512. The 512 mean is raised by a few positions
(max 35.3, SEM 0.010, about 6× its 4K SEM). This Qwen3-4B level is the base difference
of the OpenVINO GPU path against llama.cpp in this setup.

### gemma-4

All three gemma-4 models show a non-zero difference on paths 3 and 5 from 4K to 32K.
Over that range the size does not depend on length. gemma-4-12b is the largest, at
0.18–0.25 Mean KLD and about 86 % same-top. Its PPL ratio stays between 0.987 and 1.015.

At 512 (chunk length 512, scored positions 256–510, graph `n_kv` 1024) all three are
at the floor in Batch mode; gemma-4-12b is only slightly above it in the tail. So the
difference appears somewhere between a 512-token and a 4096-token chunk. The cause has
not been checked; the gemma-4 sliding-window size relative to these lengths is one
thing to look at (see Open questions).

In Step mode at 512, llama.cpp's own Step-vs-Batch difference for gemma-4-12b is large
(Mean 0.214, same-top 87.1 %). Paths 3 and 5 are at 0.086.

The online-graph report found gemma-4-12b at Mean KLD 0.314 and attributed it to
shared-KV prefill rows not being pruned. Whether the offline graphs share the same cause
has not been checked.

### Reference floor

Path 1 Batch compared with itself has P99 ≤ 4e-5 and max ≤ 7e-5 in 54 of 55 cells
(11 models × 5 lengths). The exception is gemma-4-E2B at 32K: max 0.361 at one
position, mean 0.000022. Its P99 (0.000037) is still at the floor.

## Coverage

| item | status |
| --- | --- |
| 512 tier, all models, Batch and Step | done |
| Step mode (per-token decode) at 4K–32K | not run |
| Path 3 with b1024 bucket | not run |
| Path 6 (GenAI + OpenVINO reader with paged attention) | no KLD support |
| Panther Lake | not run; device-specific, do not mix with these numbers |

## Open questions

1. **Does the Phi-4-mini 4K difference come from RoPE table selection?** Keep the input
   below 4096 and change only `n_kv` across the 4096 boundary. Expected: floor with
   `-c 4096`, about 0.1 with `-c 4352`.

   ```powershell
   # Repository root; path 3 only.
   Set-Location 'D:\workspace\llama-work-note' -ErrorAction Stop
   # n_kv 4096 (not above 4096): both sides use the short table; expect Mean KLD at the floor.
   python -I .\scripts\summarize\compare_kld.py -m .\models\microsoft_Phi-4-mini-instruct-Q4_K_M.gguf -s 1,3 -b 512 -c 4096 -x 2048 -T kld-phi4-rope-4096
   # n_kv 4352 (above 4096): graph uses the long table; expect Mean KLD near 0.1.
   python -I .\scripts\summarize\compare_kld.py -m .\models\microsoft_Phi-4-mini-instruct-Q4_K_M.gguf -s 1,3 -b 512 -c 4352 -x 2048 -T kld-phi4-rope-4352
   ```

2. **Is the path 4 growth on Llama caused by the ignored `rope_freqs.weight`?** Run the
   same models with the GGUF frontend reader instead of `LEGACY` and compare the 16K
   and 32K rows.
3. **What causes the gemma-4 difference on the offline graphs?** Compare with the online
   graph cause (shared-KV prefill rows) and check whether the exported graphs keep the
   rows that llama.cpp prunes. The difference is absent at 512 and present at 4096;
   read the sliding-window size from each GGUF metadata and run chunk lengths between
   512 and 4096 to find where it starts.

   ```powershell
   # Repository root; gemma-4-E2B, paths 1 and 3, Batch only.
   Set-Location 'D:\workspace\llama-work-note' -ErrorAction Stop
   # Chunk 1024, n_kv 2048: Mean KLD at the floor means the difference starts above 1024.
   python -I .\scripts\summarize\compare_kld.py -m .\models\google_gemma-4-E2B-it-Q4_K_M.gguf -s 1,3 -b 512 -c 2048 -x 1024 -T kld-gemma4-e2b-1024
   # Chunk 2048, n_kv 4096: same check one step longer.
   python -I .\scripts\summarize\compare_kld.py -m .\models\google_gemma-4-E2B-it-Q4_K_M.gguf -s 1,3 -b 512 -c 4096 -x 2048 -T kld-gemma4-e2b-2048
   ```

4. **Why does gemma-4-E2B at 32K have one reference self-compare position at 0.361?**
   Locate the position in the path 1 log and check whether it repeats on a second run.
5. **Where do the Qwen3-4B Step outliers come from?** Paths 3 and 5 at 512 Step have
   max KLD 2.0 and 4.0 against 0.41 for llama.cpp Step. Locate the positions in the
   per-position output of both logs and check whether they repeat on a second run.
6. **Why do paths 3 and 5 differ in Step mode but not in Batch mode?** In Batch they
   are identical for all 55 cells; in Step the max column differs (e.g. Qwen3.5-4B 0.69
   vs 1.69).

## Raw data

On this machine, under `D:\workspace\llama-work-note\results\compare-kld\`:

- Batch summaries: `_batch\ggml029-kld-batch-{4096,8192,16384,32768}\summary-*.md` and
  `_batch\ggml029-kld-both-512\summary-20261221-093422.md` (512, Batch and Step)
- Per-model summaries (with P99.9, RMS dp, log paths): `<model>\ggml029-kld-both-512\`,
  `<model>\ggml029-kld-batch-{4096,8192,16384}\` and `<model>\kld-batch-32768\`
- Reference files: `results\kld\base\<model>_wiki.test_ctx<x>_chunks<n>_Vulkan1[-swafull]_llama.cpp-20261112-dd6b94.kld`
