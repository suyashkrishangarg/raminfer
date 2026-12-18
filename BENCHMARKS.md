# Benchmarks

Every table below is produced by `scripts/bench_ab.py`: alternating ABBA runs on one model file,
median and spread, thermal guard active. Vendor numbers are labelled as vendor numbers.
The local `llama.cpp` baseline binary for the 2026-12-18 runs below is `tools/prism_cpu/llama-bench.exe` (PrismML fork, CPU `-t 4`); raw per-run samples and thermal metadata are saved in `benchmarks/`.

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
