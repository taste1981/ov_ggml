r"""Aggregate the results\*.txt of run_all.bat into results\SUMMARY.md.

GGML files: "run <i>: prompt <n> tokens, TTFT <t> ms, TPOT <x> ms/tok, gen <g> tokens" lines and a
final "MED TTFT <m> ms  TPOT <y> ms/tok". llama.cpp files: the llama-bench markdown table rows
"pp<n>" (t/s) and "tg<n>" (t/s): TTFT = n / pp t/s, TPOT = 1000 / tg t/s.

usage: python collect.py <results_dir>
"""
import math
import re
import sys
from pathlib import Path

def load_ggml(path):
    med = None
    last = None
    for line in Path(path).read_text(errors="replace").splitlines():
        m = re.search(r"run \d+: prompt (\d+) tokens, TTFT ([\d.]+) ms, TPOT ([\d.]+) ms/tok, gen (\d+) tokens", line)
        if m:
            last = dict(prompt=int(m[1]), ttft=float(m[2]), tpot=float(m[3]), gen=int(m[4]))
        m = re.search(r"MED TTFT ([\d.]+) ms  TPOT ([\d.]+) ms/tok", line)
        if m:
            med = dict(ttft=float(m[1]), tpot=float(m[2]))
    if not med or not last:
        return None
    return dict(ttft=med["ttft"], tpot=med["tpot"], prompt=last["prompt"], gen=last["gen"])

def load_llamacpp(path):
    pp = tg = None
    for line in Path(path).read_text(errors="replace").splitlines():
        m = re.search(r"\|\s*pp(\d+)\s*\|\s*([\d.]+)", line)
        if m:
            pp = (int(m[1]), float(m[2]))
        m = re.search(r"\|\s*tg(\d+)\s*\|\s*([\d.]+)", line)
        if m:
            tg = (int(m[1]), float(m[2]))
    if not pp or not tg:
        return None
    return dict(ttft=pp[0] / pp[1] * 1000.0, tpot=1000.0 / tg[1], prompt=pp[0], gen=tg[0])

def main():
    results = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    rows = {}  # (model, prompt_len) -> {"ggml": ..., "llamacpp": ...}
    for f in sorted(results.glob("*.ggml.txt")):
        stem = f.stem
        model, plen, _stack = stem.rsplit(".", 2)
        rows.setdefault((model, plen), {})["ggml"] = load_ggml(f)
    for f in sorted(results.glob("*.llamacpp.txt")):
        stem = f.stem
        model, plen, _stack = stem.rsplit(".", 2)
        rows.setdefault((model, plen), {})["llamacpp"] = load_llamacpp(f)

    out = ["# GGUF frontend + GGML/Vulkan vs llama.cpp/Vulkan", "",
           "TTFT = prefill to the first token (ms); TPOT = per-token decode (ms/token). The GGML column "
           "is the median of 5 measured GenAI runs; llama.cpp is llama-bench's average of 5 repetitions. "
           "Ratios use llama.cpp as 1.00x.", ""]
    for model in sorted({m for m, _ in rows}):
        out.append(f"## {model}")
        out.append("")
        out.append("| Prompt (GGML tokens / llama.cpp tokens) | GGML TTFT | llama.cpp TTFT | ratio | GGML TPOT | llama.cpp TPOT | ratio |")
        out.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for plen in ("2048", "4096", "8192"):
            r = rows.get((model, plen), {})
            g, l = r.get("ggml"), r.get("llamacpp")
            if not g or not l:
                out.append(f"| {plen} | missing ({bool(g)}/{bool(l)}) | | | | | |")
                continue
            out.append(f"| {g['prompt']} / {l['prompt']} | {g['ttft']:.1f} | {l['ttft']:.1f} | "
                       f"{g['ttft']/l['ttft']:.2f}x | {g['tpot']:.2f} | {l['tpot']:.2f} | {g['tpot']/l['tpot']:.2f}x |")
        out.append("")
    (results / "SUMMARY.md").write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {results / 'SUMMARY.md'}")

if __name__ == "__main__":
    main()
