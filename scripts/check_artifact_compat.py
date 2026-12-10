"""Check the ov-cgraph-v2 artifact contract between dump_cgraph and the GGML plugin (L12 / P4.4).

usage: python -I check_artifact_compat.py --dump-cgraph <dump_cgraph.exe> --ggml-llm <ggml_llm.exe>
           --model <model.gguf> [--expected-ggml-version 0.23.0] [--backend CPU]
           [--first-token-id N] [--workdir DIR] [--keep-workdir]

Dumps one single-token decoder artifact with a llama.cpp reference (REF_OUT, NO_FILL), then runs seven
checks: the artifact's schema, a GGML_REF round trip through ggml_llm, four mutated artifacts that the
plugin must reject with a clean error, and one ggml_version mismatch that must only warn. Prints
[PASS]/[FAIL] per check and exits 0 only when all pass. The policy it checks is
ggml-cgraph-generator docs/ARTIFACT_VERSIONING.md.

The reference is only comparable when the dumped token is the first token GenAI feeds, so the dump
uses ALL_LOGITS=1 PROMPT_IDS=<id> (dump_cgraph's only way to choose the token). The id defaults to the
GGUF's tokenizer.ggml.bos_token_id, which is right for models whose chat template starts with BOS;
pass --first-token-id otherwise.
The OpenVINO, GenAI and ggml DLLs must sit next to ggml_llm.exe or be on PATH.
"""
import argparse
import copy
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir from sys.path
from gguf_meta import read_str, read_value  # noqa: E402

COSINE = re.compile(r"cosine similarity\s+([0-9.]+)")
DIVERGING = re.compile(r"compared \d+ nodes, (\d+) diverging shown")


def bos_token_id(gguf):
    with open(gguf, "rb") as f:
        magic, _, _, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", magic
        for _ in range(n_kv):
            key = read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            value = read_value(f, vtype)
            if key == "tokenizer.ggml.bos_token_id":
                return value
    raise SystemExit(f"{gguf} has no tokenizer.ggml.bos_token_id: pass --first-token-id")


def run(cmd, env_extra=None):
    env = dict(os.environ, **(env_extra or {}))
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, timeout=1800)
    return r.returncode, r.stdout, r.stderr


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dump-cgraph", required=True, type=Path)
    ap.add_argument("--ggml-llm", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--expected-ggml-version", default="0.23.0")
    ap.add_argument("--backend", default="CPU", help="GGML_BACKEND, e.g. CPU or Vulkan1")
    ap.add_argument("--first-token-id", type=int, help="token GenAI feeds first (default: GGUF BOS)")
    ap.add_argument("--workdir", type=Path, help="scratch dir (default: a temporary dir)")
    ap.add_argument("--keep-workdir", action="store_true", help="keep the temporary dir")
    args = ap.parse_args()
    for p in (args.dump_cgraph, args.ggml_llm, args.model):
        if not p.is_file():
            raise SystemExit(f"not found: {p}")

    tmp = not args.workdir
    work = Path(tempfile.mkdtemp(prefix="artifact_compat_")) if tmp else args.workdir
    work.mkdir(parents=True, exist_ok=True)
    print(f"workdir: {work}")

    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")

    def llm(artifact, compile_only=False, env_extra=None):
        cmd = [args.ggml_llm, args.model, artifact, "Hello", 1, f"GGML_BACKEND={args.backend}"]
        if compile_only:
            cmd.append("COMPILE_RUNS=1")
        return run(cmd, env_extra)

    # n_kv 256: with NO_FILL llama.cpp pads the mask to 256 cells, and the decoder runner requires
    # the mask width to equal n_kv.
    d1, ref = work / "d1.json", work / "ref.bin"
    first = args.first_token_id if args.first_token_id is not None else bos_token_id(args.model)
    rc, out, err = run([args.dump_cgraph, args.model, d1, 256],
                       {"N_TOKENS": "1", "NO_FILL": "1", "REF_OUT": str(ref),
                        "ALL_LOGITS": "1", "PROMPT_IDS": str(first)})
    if rc != 0 or not d1.is_file():
        print(out[-2000:] + err[-2000:])
        raise SystemExit(f"dump_cgraph failed with exit code {rc}")
    doc = json.loads(d1.read_text(encoding="utf-8"))

    # 1. schema contract
    problems = []
    if doc.get("format") != "ov-cgraph-v2":
        problems.append(f"format {doc.get('format')!r}")
    prod = doc.get("producer")
    if not isinstance(prod, dict) or not all(isinstance(prod.get(k), str) and prod.get(k)
                                             for k in ("project", "commit", "ggml_version")):
        problems.append(f"producer {prod!r}")
    elif prod["ggml_version"] != args.expected_ggml_version:
        problems.append(f"producer.ggml_version {prod['ggml_version']} != {args.expected_ggml_version}")
    recipes = doc.get("input_recipes")
    inputs = {l["id"] for l in doc.get("leaves", []) if l.get("is_input") and "data_b64" not in l}
    if not isinstance(recipes, dict) or not recipes:
        problems.append("input_recipes missing or empty")
    elif inputs - recipes.keys():
        problems.append(f"inputs without a recipe: {sorted(inputs - recipes.keys())}")
    short = [n["id"] for n in doc.get("nodes", []) if len(n.get("op_params", [])) != 16]
    if short:
        problems.append(f"{len(short)} nodes without 16 op_params words, e.g. {short[0]}")
    check("schema_contract", not problems, "; ".join(problems))

    # 2. GGML_REF round trip: exact replay of llama.cpp's decode, no version warning
    rc, out, err = llm(d1, env_extra={"GGML_REF": str(ref)})
    cos, div = COSINE.search(err), DIVERGING.search(err)
    ok = rc == 0 and "[GGML] warning:" not in err and cos and float(cos[1]) >= 0.999 and div and div[1] == "0"
    check("positive_ref_parity", bool(ok),
          f"exit {rc}, cosine {cos[1] if cos else '?'}, diverging {div[1] if div else '?'}"
          + (", unexpected [GGML] warning" if "[GGML] warning:" in err else ""))

    # 3-6. mutated artifacts the plugin must reject; ggml_llm exits 1 after printing the exception
    def mutated(name, edit):
        d = copy.deepcopy(doc)
        edit(d)
        path = work / f"{name}.json"
        path.write_text(json.dumps(d), encoding="utf-8")
        return path

    def reject(name, edit, expect):
        rc, out, err = llm(mutated(name, edit), compile_only=True)
        text = out + err
        check(name, rc == 1 and expect in text,
              f"exit {rc}" + ("" if expect in text else f", missing {expect!r}"))

    first_recipe = next(iter(recipes)) if isinstance(recipes, dict) and recipes else None
    reject("reject_v1", lambda d: d.update(format="ov-cgraph-v1"), "ov-cgraph-v1")
    reject("reject_v99", lambda d: d.update(format="ov-cgraph-v99"), "unrecognised cgraph artifact format")
    reject("reject_missing_producer", lambda d: d.pop("producer"), "missing required 'producer' object")
    reject("reject_unknown_recipe",
           lambda d: d["input_recipes"][first_recipe].update(kind="nonexistent_recipe_kind"),
           "this plugin does not implement the kind")

    # 7. ggml_version mismatch: warning only, the run still succeeds
    other = "9.9.9" if args.expected_ggml_version == "0.24.0" else "0.24.0"
    rc, out, err = llm(mutated("warn_ggml_version_mismatch",
                               lambda d: d["producer"].update(ggml_version=other)))
    warn = next((l for l in err.splitlines() if "[GGML] warning:" in l), "")
    check("warn_ggml_version_mismatch", rc == 0 and other in warn and args.expected_ggml_version in warn,
          f"exit {rc}, warning {'found' if warn else 'missing'}")

    passed = sum(results)
    print(f"{passed}/{len(results)} checks passed")
    if tmp and args.keep_workdir:
        print(f"kept {work}")
    elif tmp:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
