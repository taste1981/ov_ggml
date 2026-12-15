# Level 2 KLD sweep on the limited model set (the Panther Lake perf models): per model,
# dump llama.cpp logits twice (batched whole-corpus decode, and per-token decode = the
# apples-to-apples reference for the GGML device's per-token path) and our GGML-device logits
# (per-token, same ids), then report KLD/PPL/same-top of ours vs each reference.
# usage: python kld_sweep.py
import json, os, subprocess, sys, time

OUT = r"H:\Dev\workspace\harness\ggml-029-correctness\level2"
CORPUS = r"H:\Dev\workspace\harness\ggml-029-correctness\corpus_4k.txt"
LLAMA_DUMP = r"H:\Dev\ggml_review\_experiments\llamacpp_dump\build\Release\dump_llamacpp.exe"
GGML_DUMP = r"H:\Dev\ggml_review\_build\ggml_requests_gguf_runtime\Release\dump_ggml.exe"
LLAMA_BIN = r"H:\Dev\ggml_review\llama.cpp\build-cli\bin\Release"
OV_BIN = r"H:\Dev\ggml_review\openvino_gguf_runtime\bin\intel64\Release"
GENAI_BIN = r"H:\Dev\ggml_review\_build\genai_gguf_runtime\openvino_genai"
KLD = r"H:\Dev\workspace\harness\ggml-029-correctness\kld_compare.py"

# The Panther Lake perf set (paths from level1_cpu.json)
level1 = json.load(open(r"H:\Dev\workspace\harness\ggml-029-correctness\level1\level1_cpu.json"))
WANT = {"gemma-4-12B-it-Q4_K_M", "Qwen_Qwen3.5-4B-Q4_K_M", "Qwen3-4B-Q4_K_M",
        "Llama-3.2-1B-Instruct-Q4_K_M", "microsoft_Phi-4-mini-instruct-Q4_K_M"}
MODELS = [(r["model"], r["gguf"]) for r in level1 if r["model"] in WANT]
os.makedirs(OUT, exist_ok=True)

def run(cmd, timeout, extra_path=None, quiet=True):
    env = dict(os.environ)
    if extra_path:
        env["PATH"] = extra_path + os.pathsep + env.get("PATH", "")
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, env=env)
    out = (p.stdout or "") + (p.stderr or "")
    if p.returncode != 0:
        print(f"    FAIL rc={p.returncode}: {out[-300:]}", flush=True)
    elif not quiet:
        print("    " + " | ".join(out.strip().splitlines()[-2:]), flush=True)
    return p.returncode

summary = []
for i, (tag, gguf) in enumerate(MODELS):
    t0 = time.time()
    print(f"[{i+1}/{len(MODELS)}] {tag}", flush=True)
    tag_dir = os.path.join(OUT, tag)
    os.makedirs(tag_dir, exist_ok=True)
    ids = os.path.join(tag_dir, "ids.txt")
    llama_b = os.path.join(tag_dir, "llama_batched.bin")
    llama_t = os.path.join(tag_dir, "llama_token.bin")
    ggml_b = os.path.join(tag_dir, "ggml.bin")
    if run([LLAMA_DUMP, gguf, CORPUS, ids, llama_b, "0", "0"], 3600, LLAMA_BIN) != 0:
        summary.append({"model": tag, "verdict": "FAIL batched"}); continue
    if run([LLAMA_DUMP, gguf, CORPUS, ids, llama_t, "0", "1"], 7200, LLAMA_BIN) != 0:
        summary.append({"model": tag, "verdict": "FAIL token"}); continue
    if run([GGML_DUMP, gguf, ids, ggml_b, "GGML_BACKEND=CPU"], 7200, OV_BIN + os.pathsep + GENAI_BIN) != 0:
        summary.append({"model": tag, "verdict": "FAIL ggml"}); continue
    for ref_name, ref in (("batched", llama_b), ("token", llama_t)):
        p = subprocess.run(["python", KLD, ids, ref, ggml_b, f"{tag} vs llama-{ref_name}"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
        print("    " + (p.stdout or p.stderr).strip().replace("\n", "\n    "), flush=True)
    summary.append({"model": tag, "verdict": "done", "seconds": round(time.time() - t0)})
    json.dump(summary, open(os.path.join(OUT, "kld_summary.json"), "w"), indent=1)
print("\nDONE:", json.dumps(summary, indent=1))
