# Level 1: short-prompt inference correctness on ggml 0.29.
# For each of the 36 previously-validated models: run our GGUF FE + GGML backend (via GenAI
# LLMPipeline, ggml_llm.exe) and llama.cpp (llama-cli, CPU greedy) on the same prompt, compare
# the generated text. Usage: python level1_sweep.py [start end]  (1-based slice, optional)
import glob, json, os, re, subprocess, sys, time

E2E_DIR = r"H:\Dev\ggml_review\_e2e\gguf_runtime\e2e"
OUT_DIR = r"H:\Dev\workspace\harness\ggml-029-correctness\level1"
GGML_LLM = r"H:\Dev\ggml_review\_build\ggml_llm_gguf_runtime\Release\ggml_llm.exe"
LLAMA_CLI = r"H:\Dev\ggml_review\llama.cpp\build-cli\bin\Release\llama-cli.exe"
OV_BIN = r"H:\Dev\ggml_review\openvino_gguf_runtime\bin\intel64\Release"
GENAI_BIN = r"H:\Dev\ggml_review\_build\genai_gguf_runtime\openvino_genai"
PROMPT = "The capital of France is"
N_TOKENS = 32

os.makedirs(OUT_DIR, exist_ok=True)

def parse_cmdline(first_line):
    # 'H:\...\ggml_llm.exe <gguf> GGML <prompt> <n> [KEY=value ...]'
    parts = first_line.strip().split(" ", 3)
    exe, gguf = parts[0], parts[1]
    rest = parts[2] + " " + parts[3]
    m = re.match(r"GGML (.*?) (\d+)(.*)$", rest)
    prompt, n, args = m.group(1), m.group(2), m.group(3).strip()
    return exe, gguf, prompt, int(n), args

def run(cmd, timeout, extra_path=None):
    env = dict(os.environ)
    if extra_path:
        env["PATH"] = extra_path + os.pathsep + env.get("PATH", "")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace", env=env)
        return p.returncode, (p.stdout or ""), (p.stderr or "")
    except subprocess.TimeoutExpired:
        return "timeout", "", ""

def llama_text(out):
    # llama-cli prints a banner ("Loading model...", ASCII art, model info, "available
    # commands:"), then the prompt echo ("> <prompt>"), then the generated text, then the
    # perf line. Keep only the region between the LAST prompt echo and the perf line.
    lines = out.splitlines()
    # the LAST echo with real content (the trailing empty "> " before "Exiting..." matches too)
    last_echo = -1
    for i, line in enumerate(lines):
        if line.startswith("> ") and line.strip() != ">":
            last_echo = i
    if last_echo >= 0:
        lines = lines[last_echo + 1:]
    else:
        # no echo seen: drop the banner heuristically
        for i, line in enumerate(lines):
            if line.strip().startswith("available commands:"):
                lines = lines[i + 1:]
                break
    text = []
    for line in lines:
        if "[ Prompt:" in line or line.strip().startswith(("Exiting", "llama_perf_")):
            break
        text.append(line)
    return " ".join(" ".join(text).split())

def ggml_text(out):
    # ggml_llm prints streamed text, then a final "load ... ms" metrics line
    text = out.split("\nload ")[0]
    return " ".join(text.split())

def main():
    logs = sorted(glob.glob(os.path.join(E2E_DIR, "*.CPU.new_def.log")))
    print(f"{len(logs)} models from e2e CPU new_def logs")
    if len(sys.argv) == 3:
        a, b = int(sys.argv[1]) - 1, int(sys.argv[2])
        logs = logs[a:b]
        print(f"slice: {a + 1}..{b} of {len(logs)}")
    results = []
    for i, log in enumerate(logs):
        with open(log, encoding="utf-8", errors="replace") as f:
            first = f.readline()
        exe, gguf, prompt, n, args = parse_cmdline(first)
        tag = os.path.basename(log)[:-len(".CPU.new_def.log")]
        print(f"[{i+1}/{len(logs)}] {tag}", flush=True)
        row = {"model": tag, "gguf": gguf}
        # llama.cpp reference (CPU greedy; the passthrough template feeds the raw prompt text
        # so both sides tokenize the same sequence). llama.cpp's console picks its display
        # stream by tty-ness (stderr when it's a terminal, stdout when piped), so parse the
        # concatenation of both.
        rc, out, err = run([LLAMA_CLI, "-m", gguf, "-p", prompt, "-n", str(n), "-c", "512",
                            "--temp", "0", "-ngl", "0", "--simple-io", "--no-display-prompt",
                            "--chat-template", "{{ messages[0]['content'] }}", "--log-disable"], 1500)
        if rc != 0:
            row["llamacpp"] = f"FAIL rc={rc}"
        else:
            open(os.path.join(OUT_DIR, tag + ".llamacpp.txt"), "w", encoding="utf-8").write(out + err)
            row["llamacpp"] = llama_text(out + err)
        for label, extra in (("ours_def", []), ("ours_512b8", ["GGML_CONTEXT_SIZE=512", "GGML_PREFILL_BUCKETS=8"])):
            # our stack (GGUF FE + GGML backend, via GenAI; RAW_PROMPT=1 disables the chat
            # template). def = default bucket shapes; 512b8 = the artifact-matched shapes
            # (bit-exact in the 12-15 sweep).
            rc, out, _ = run([GGML_LLM, gguf, "GGML", prompt, str(n), "GGML_BACKEND=CPU", "RAW_PROMPT=1"] + extra, 1500,
                             extra_path=OV_BIN + os.pathsep + GENAI_BIN)
            if rc != 0:
                row[label] = f"FAIL rc={rc}"
            else:
                open(os.path.join(OUT_DIR, tag + f".{label}.txt"), "w", encoding="utf-8").write(out)
                row[label] = ggml_text(out)
        # classify
        if row["llamacpp"].startswith("FAIL") or row["ours_def"].startswith("FAIL") or row["ours_512b8"].startswith("FAIL"):
            row["verdict"] = "FAIL"
        elif row["llamacpp"] == row["ours_512b8"]:
            row["verdict"] = "same" if row["llamacpp"] == row["ours_def"] else "same@512b8 (def diverged)"
        else:
            # common-prefix length
            a_, b_ = row["llamacpp"], row["ours_512b8"]
            k = 0
            for ca, cb in zip(a_, b_):
                if ca != cb:
                    break
                k += 1
            row["verdict"] = f"diverged@{k} (512b8)"
        results.append(row)
        print(f"    {row['verdict']}", flush=True)
    with open(os.path.join(OUT_DIR, "level1_cpu.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    same = sum(1 for r in results if r["verdict"] == "same")
    fail = sum(1 for r in results if r["verdict"] == "FAIL")
    print(f"\nDONE: {same} same, {len(results) - same - fail} diverged, {fail} failed")
    for r in results:
        if r["verdict"] != "same":
            print(f"  {r['model']}: {r['verdict']}")
            print(f"    llama.cpp: {r['llamacpp'][:120]!r}")
            print(f"    ours 512b8: {r['ours_512b8'][:120]!r}")
            print(f"    ours def:   {r['ours_def'][:120]!r}")

if __name__ == "__main__":
    main()
