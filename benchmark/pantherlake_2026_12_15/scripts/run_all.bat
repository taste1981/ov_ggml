@echo off
rem Runs every model x prompt length on both stacks into results\.
rem GGML side: GenAI LLMPipeline(model.gguf, "GGML") through perf_genai.exe (GenAI perf metrics,
rem 1 warmup + reps measured, medians). llama.cpp side: llama-bench, -ub 1024, flash attn.
rem usage: run_all.bat [reps]   (reps default 5; use 1 for a quick verification pass)
setlocal enabledelayedexpansion
cd /d "%~dp0.."
if not exist results mkdir results
set REPS=5
if not "%~1"=="" set REPS=%~1

for %%p in (2048 4096 8192) do (
  for %%f in (models\*.gguf) do (
    set "M=%%~nf"
    echo === !M! p%%p ===
    bin_ggml\perf_genai.exe "%%f" "ids\prompt_text_%%p.txt" 128 GGML_BACKEND=Vulkan0 GGML_CONTEXT_SIZE=16384 GGML_PREFILL_BUCKETS=1024 PERF_RUNS=%REPS% PERF_WARMUP=1 > "results\!M!.%%p.ggml.txt" 2>&1
    bin_llamacpp\llama-bench.exe -m "%%f" -p %%p -n 128 -ub 1024 -fa on -r %REPS% > "results\!M!.%%p.llamacpp.txt" 2>&1
  )
)
python scripts\collect.py results
