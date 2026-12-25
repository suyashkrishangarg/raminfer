# Benchmarks

Unless a section says otherwise, every table below is produced by `scripts/bench_ab.py`: alternating ABBA runs on one model file,
median and spread, thermal guard active. Vendor numbers are labelled as vendor numbers.
The local `llama.cpp` baseline binary for the 2026-12-18 runs below is `tools/prism_cpu/llama-bench.exe` (PrismML fork, CPU `-t 4`); raw per-run samples and thermal metadata are saved in `benchmarks/`.

### 2026-12-26 - NVIDIA GeForce RTX 5070, whole model on the GPU

Tokens per second, raminfer / llama.cpp b13712 (CUDA build, `-ngl 99 -fa 1`), same GGUF files (packed for raminfer), Windows 11,
driver CUDA 13.3. Not made with `bench_ab.py`: two alternating rounds of `raminfer bench -r 5` and `llama-bench -r 5`; each engine's
better round is shown. The first ~48 generated tokens of raminfer include the tuning of its L2 prefetch.

| Model | Prompt, 512 tokens | Prompt, 2048 tokens | Generation |
|---|---:|---:|---:|
| Qwen3.5-0.8B Q8_0 | **37,656** / 36,164 | **35,864** / 34,394 | **617** / 515 (+20%) |
| Qwen3-0.6B Q8_0 | **48,493** / 45,931 | 37,202 / **40,003** | **745** / 593 (+26%) |
| Qwen3.5-0.8B Q4_K_M | **35,174** / 34,445 | **33,752** / 33,043 | **805** / 603 (+34%) |
| Qwen3.5-4B Q4_K_M | 8,232 / **8,764** | 7,936 / **8,653** | **198** / 174 (+14%) |
| Qwen3-8B Q4_K_M | 5,159 / **5,452** | 4,750 / **5,308** | **122** / 119 (+2%) |

### 2026-12-18 - Qwen3.5-0.8B-Q8_0.packed on 13th Gen Intel(R) Core(TM) i5-13420H

| Workload | raminfer | llama.cpp | Best delta |
|---|---:|---:|---:|
| pp512 | 370.37 ± 60.64 t/s | 227.49 ± 72.95 t/s | +62.8% |
| tg128 | 51.85 ± 7.06 t/s | 44.82 ± 1.42 t/s | +15.7% |

Threads: 4 · GPU: off · runs: 3 · cooldown: 5.0s · thermal guard: each run starts within 90% of the 200% peak clock and under 12% foreign CPU load
Commit `88262a4` · power plan: High performance

### 2026-12-18 - Qwen3.5-4B-Q4_K_M.packed on 13th Gen Intel(R) Core(TM) i5-13420H

| Workload | raminfer | llama.cpp | Best delta |
|---|---:|---:|---:|
| pp512 | 70.14 ± 6.29 t/s | 49.34 ± 3.20 t/s | +42.2% |
| tg128 | 13.33 ± 0.36 t/s | 11.90 ± 0.36 t/s | +12.1% |

Threads: 4 · GPU: off · runs: 3 · cooldown: 5.0s · thermal guard: each run starts within 90% of the 211% peak clock and under 12% foreign CPU load
Commit `88262a4` · power plan: High performance

### 2026-12-18 - Qwen3.5-0.8B-Q4_K_M.packed on 13th Gen Intel(R) Core(TM) i5-13420H

| Workload | raminfer | llama.cpp | Best delta |
|---|---:|---:|---:|
| pp512 | 465.69 ± 31.42 t/s | 340.84 ± 12.15 t/s | +36.6% |
| tg128 | 71.56 ± 3.50 t/s | 56.51 ± 1.19 t/s | +26.6% |

Threads: 4 · GPU: off · runs: 3 · cooldown: 5.0s · thermal guard: each run starts within 90% of the 211% peak clock and under 12% foreign CPU load
Commit `1c72ca5` · power plan: High performance

### 2026-12-18 - Nanbeige4.3-3B-Q4_K_M.packed on 13th Gen Intel(R) Core(TM) i5-13420H

| Workload | raminfer | llama.cpp | Best delta |
|---|---:|---:|---:|
| pp512 | 39.57 ± 0.75 t/s | 27.20 ± 1.03 t/s | +45.5% |
| tg64 | 9.53 ± 0.22 t/s | 8.76 ± 0.23 t/s | +8.8% |

Threads: 4 · GPU: off · runs: 3 · cooldown: 5.0s · thermal guard: each run starts within 90% of the 201% peak clock and under 12% foreign CPU load
Commit `1c72ca5` · power plan: High performance

### 2026-12-18 - Ternary-Bonsai-2.5-27B-PQ2_0-mtp.packed on 13th Gen Intel(R) Core(TM) i5-13420H

| Workload | raminfer | llama.cpp | Best delta |
|---|---:|---:|---:|
| pp64 | 15.85 ± 0.28 t/s | 8.37 ± 0.19 t/s | +89.3% |
| tg32 | 5.70 ± 0.16 t/s | 3.23 ± 0.08 t/s | +76.7% |

Threads: 4 · GPU: off · runs: 2 · cooldown: 5.0s · thermal guard: each run starts within 90% of the 204% peak clock and under 12% foreign CPU load
Commit `1c72ca5` · power plan: High performance

### 2026-12-18 - Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.packed on 13th Gen Intel(R) Core(TM) i5-13420H

| Workload | raminfer | llama.cpp | Best delta |
|---|---:|---:|---:|
| pp64 | 17.86 ± 1.42 t/s | 2.07 ± 0.02 t/s | +764.6% |
| tg32 | 5.70 ± 0.04 t/s | 1.77 ± 0.04 t/s | +221.9% |

Threads: 4 · GPU: off · runs: 2 · cooldown: 5.0s · thermal guard: each run starts within 90% of the 209% peak clock and under 12% foreign CPU load
Commit `1c72ca5` · power plan: High performance
