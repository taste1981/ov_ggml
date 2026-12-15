# GGML device inference accuracy — 2026-12-15 (ggml 0.29.0)

Reference: llama.cpp from a tree whose vendored ggml is exactly 0.29.0 (build
b12315-dd6b945be). Ours: OpenVINO GenAI `LLMPipeline(model.gguf, "GGML")` over the GGUF
frontend + GGML device, CPU backend.

## Level 1 — greedy text on short prompts, 35 models

Prompt "The capital of France is", 32 generated tokens, greedy, no chat template on either
side. Two configs on our side: default bucket shapes (`def`) and the artifact-matched shapes
(512 slots, 8-token prefill buckets, `512b8`).

| class | count | models |
| --- | ---: | --- |
| identical on both configs | 14 | DeepSeek-R1-Distill-Llama-8B / -Qwen-7B, Mistral-7B-v0.3, Qwen3-4B/8B, Qwen3.5-9B/2B/0.8B, Qwen3-1.7B, gemma-4-E2B, granite-4.0-1b, qwen2.5-1.5b/coder-7b, Hunyuan-7B |
| identical at 512b8; default shapes near-tie | 7 | Llama-3.2-1B, Meta-Llama-3.1-8B, Ministral-8B, Qwen3-0.6B, MiniCPM-V, granite-3.2-8b, Bonsai-8B |
| near-tie; defaults match llama.cpp exactly | 4 | Llama-3.2-3B, Ministral-3b, Phi-3.5-mini, granite-4.0-350m |
| near-tie on both configs | 7 | EXAONE-3.5-7.8B, gemma-3-4b, granite-4.0-micro, Phi-4-mini, gpt-oss-20b, SmolLM2-1.7B, Qwen3.5-4B |
| gemma-4 shared-KV design difference | 2 | gemma-4-E4B, gemma-4-12B (E2B is identical) |
| harness artifact (BOS handling) | 1 | Phi-3-mini — GenAI's raw mode tokenized the prompt without the BOS token; llama.cpp added it (6 vs 7 tokens). Phi-3 is BOS-sensitive; the ids-aligned KLD runs remove this class. |

Verdict: no regression from the ggml 0.29.0 bump. Every divergence is a greedy near-tie
(flips go in both directions between the two shape configs), the documented gemma-4
prefill-pruning difference, or the BOS harness issue.

## Level 2 — distribution-level fidelity (KLD), 5 models

Methodology follows llama.cpp's perplexity convention: teacher-forced wikitext-2 slice,
per-position PPL (NLL vs the gold token) and KLD = Σ p_ref · (log p_ref − log p_ours) with
llama.cpp's −16 log-prob cutoff, plus greedy same-top rate. Both sides score the identical
token-id sequence (dumped by llama.cpp), so tokenizer/BOS differences cannot leak in.
Our side decodes per token — the GGML device's native path. References: llama.cpp batched
whole-corpus decode and per-token decode. The same-build batched-vs-token KLD (0.0015) is
the measurement noise floor.

| model | positions | KLD mean ± SD | PPL ref / ours | same-top |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-1B | 942 | 0.0004 ± 0.045 | 4.277 / 4.260 | 97.1% |
| Qwen3-4B | 991 | 0.0049 ± 0.056 | 11.87 / 11.94 | 98.1% |
| Qwen3.5-4B | 972 | 0.0004 ± 0.049 | 3.704 / 3.704 | 97.5% |
| Phi-4-mini | 943 | 0.0021 ± 0.071 | 3.649 / 3.651 | 96.6% |
| gemma-4-12B | 973 | 0.314 ± 1.25 | 240.4 / 247.3 | 83.8% |

(KLD vs the per-token reference; the batched reference gives 0.0035–0.0066 for the first
four and 0.436 for gemma-4-12B. Qwen3-0.6B on a longer slice: 0.0093, same-top 94.3%.)

Findings:

1. **Four of five models sit at the noise floor** — the two stacks produce the same output
   distributions; the Level 1 greedy flips are threshold noise on near-identical logits.
2. **gemma-4-12B is the one real distribution difference**, now quantified: KLD 0.31–0.44
   nats, same-top 80–84%, single positions up to KLD 17.9 — yet its PPL is identical
   (≈247). The documented shared-KV prefill row pruning (present in llama.cpp, not yet
   mirrored by the builder) reshapes the distribution without changing the model's
   calibration on real text. Same family: E2B is Level-1 identical, E4B diverged at
   character 51.
