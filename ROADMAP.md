# raminfer roadmap: the fastest sub-40B local engine

**Mission.** Be the fastest and most complete way to run models up to 40B parameters on Windows and Linux x86-64,
with NVIDIA GPUs as the flagship. Beat llama.cpp, Ollama and Strata on a published weighted scorecard, per device
cell - not on a single cherry-picked benchmark.

**The rule behind every claim:** measured, reproducible, and dated. No feature is "done" because it compiles.
No speed claim without alternating runs against the reference engine on the same file, prompt and machine.

## What "at the physical ceiling" means

The ceiling is not a slogan; it is a measurable roofline per device:

- **Decode** is memory-bandwidth bound. Target: at least 90% of the streamed weight bytes divided by the achieved
  read bandwidth, after subtracting attention/KV traffic. This is why custom GEMV kernels, expert caches and
  `.packed` layouts matter more than FLOPs.
- **Prefill** is compute bound. Target: at least 70% of the device's achievable FP16/BF16 tensor-core throughput
  (NVIDIA) or AVX2/VNNI FMA throughput (CPU), with INT8/FP8 paths where the model allows.
- **Fit** is a memory-planning problem. Target: the largest model that physically fits in VRAM + RAM + SSD
  streams at a usable rate, with no silent fallback to a slow path.
- Every kernel gets: correctness vs a scalar reference, a roofline table, and a regression gate. Widths are
  generated per ISA (AVX2, AVX-VNNI, AVX-512; CUDA sm_60/61/70/75/80/86/89/90/100/103/120/121), not hand-picked.

## Scorecard (published, per device cell)

| Dimension | Weight | Win condition |
|---|---:|---|
| Correctness | 20% | Greedy output byte-identical to llama.cpp on every supported model; speculation lossless under sampling; quant KLD no worse than the reference quant |
| Speed | 25% | Never >5% slower than llama.cpp in any cell; >=10% faster on reference tiers; >= Strata on shared models |
| Memory / fit | 20% | 35B-A3B on 8 GB VRAM + 16 GB RAM at >=5 t/s; Bonsai 27B on 16 GB at >=2x llama.cpp; 128K context on 12 GB |
| Model coverage | 15% | Top 20 sub-40B families + top 5 vision + top 4 audio + TTS |
| Features / API | 10% | No Tier-A/B gaps vs the union of llama.cpp, Ollama and Strata |
| UX | 10% | One-click install, zero-config fit, model manager, OpenAI/Anthropic/Ollama APIs |

## Device matrix (the promise, made finite)

Each cell has a reference model set and a target. "Supported" means tested on real hardware, not emulated.

| Cell | Reference models | Target |
|---|---|---|
| 16 GB laptop CPU (i5-13420H, this machine) | Qwen3.5-0.8B/4B, Bonsai 27B, Qwen3.6-35B-A3B, Inkling-2-Mini | >= llama.cpp; >=2x on Bonsai and MoE streaming |
| 32-64 GB desktop CPU | Qwen3.5-9B, Qwen3.6-35B-A3B | >= llama.cpp; RAM-resident 35B at >=10 t/s |
| RTX 3060 12 GB | Qwen3.5-4B/9B, Qwen3.6-35B-A3B | >= llama.cpp in prefill and decode |
| RTX 4060 Ti 8 GB | Qwen3.5-4B, 35B-A3B (experts streamed) | 35B-A3B usable at >=5 t/s |
| RTX 4070 / 4090 / 5090 | Qwen3.5-9B, Bonsai 27B, 35B-A3B | >= llama.cpp; >= Strata on shared models |
| Linux x86-64 + NVIDIA (Colab T4, RunPod, Lambda) | same | same numbers as Windows, `io_uring` where available |
| AMD RDNA2-4 / Intel Arc | same | Phase 3: HIP/SYCL or Vulkan path, measured |
| Windows/Linux ARM64 (GB10, Graviton) | Qwen3.5-0.8B/4B | Phase 3+ |

## Phases and exit criteria

### Phase 0 - Consolidate (now, 3-4 weeks)

- [x] Speech-to-text slice shipped: `pull qwen3-asr`, tests, docs, `/lite` Speak button, committed.
- [x] MIT `LICENSE`; storage cleanup (123.8 GB free, no redundant model copies).
- [x] One-command A/B harness (`scripts/bench_ab.py`): raminfer vs llama.cpp vs Ollama vs custom engines (e.g. Strata), identical prompts, alternating ABBA runs, `GetSystemTimes` + PDH thermal guard, JSON + Markdown output.
- [ ] Finish the CUDA validation debt from 2026-12-08 (SLRU admit-bar on hardware, 3-run GPU tables, Inkling-2-Mini
      and Qwen3.6-35B-A3B CUDA paths). *(Requires NVIDIA GPU / Colab; not present on this laptop.)*
- [x] `ROADMAP.md` + `BENCHMARKS.md` in the repo; CI benchmark smoke step on the smallest model (`.github/workflows/build.yml`).

**Exit:** every number in README/ROADMAP comes from the harness; no stale counts or unverified paths.

### Phase 1 - NVIDIA leadership + four-tier memory (3 months)

- CUDA kernels for every supported quant (Q8_0/Q4_0/Q4_K-Q6_K/IQ4/NVFP4), whole-model prefill and decode.
- Tensor-core prefill (MMA), FA2-style/paged KV, FP8 E4M3 KV on Ada+, GPU-side sampling (no logits D2H),
  CUDA graphs for decode.
- Four-tier planner: VRAM trunk -> VRAM experts -> pinned RAM experts -> CPU compute on miss -> SSD,
  with async PCIe miss-sharing and per-device autotune.
- Multi-GPU layer split and MoE expert parallel for 2x consumer cards.
- PTX/cubin for sm_60 through sm_121; one binary, best image per device.

**Exit:** beat or match llama.cpp on Qwen3.5-4B/9B, Qwen3-30B-A3B and Bonsai 27B on RTX 3060 12GB, 4060 Ti 8GB,
4070, 4090 and 5090; 35B-A3B usable on 8 GB VRAM; FP8 KV default on Ada+.

### Phase 2 - Breadth under 40B (4 months)

- Generic graph executor so a new family is days, not weeks; top 20 sub-40B families (Llama 3.x, Gemma 3/4,
  Mistral/Ministral/Devstral, GPT-OSS 20B, Phi-4, GLM-4/4.1V, Nemotron Nano, Granite 4, MiniCPM, OLMo 2,
  Command R7B, Falcon3, SmolLM3, Seed-OSS, ...).
- All common GGUF quants (Q2_K-Q8_K, IQ1-IQ4, MXFP4, NVFP4) plus `raminfer quantize` and imatrix.
- Jinja chat templates, Tekken/tiktoken tokenizers, vision/audio/TTS model coverage.

**Exit:** top 20 families pass parity; `quantize` produces competitive Q2-Q8/IQ/NVFP4 files; new family bring-up
in <7 days.

### Phase 3 - Multi-vendor and product parity (4 months)

- HIP/ROCm (AMD RDNA2-4), SYCL or Vulkan (Intel Arc), Linux/Windows ARM64.
- Continuous batching + paged KV; router/multi-model LRU; `/metrics`, `/rerank`, API keys/TLS.
- Ollama management API (`create`, `pull`, `push`, `delete`, `copy`, Modelfile subset), `keep_alive`, per-request
  `num_ctx`; one-click installer and desktop shell (WebView2/Tauri around the existing UI).

**Exit:** every device cell in the matrix passes; no Tier-A/B feature gap vs the union of the three competitors.

### Phase 4 - Prove and defend (ongoing)

- `raminfer bench --submit`: signed benchmark results and a public per-device leaderboard.
- Monthly regression gates: no >2% regression on any tracked cell.
- New model family bring-up in <7 days, measured.

## Workstream rules

1. **Correctness first.** Every kernel lands with a scalar-reference test and a lossless speculation test.
2. **Benchmark honestly.** Alternating runs, same model file and prompt, report median and spread, log thermals
   and clock behavior. Vendor numbers are labelled as vendor numbers.
3. **Storage discipline.** One copy per model (`.packed` preferred); raw GGUF deleted after the packed file is
   verified; downloads only for tests or catalog entries that are actually exercised.
4. **No silent fallbacks.** If a path is not implemented (e.g. a quant on CUDA), say so in the startup line and docs.
5. **Docs track code.** `progress.md` and README are updated in the same commit as the feature.

## Non-goals

No models over 40B total; no training or fine-tuning; no macOS/Metal; no mobile; no cloud inference service;
no multi-node RPC clusters; no enterprise SSO/multi-tenancy; no formats nobody publishes. These keep the goal
finite and the engineering focused.

## Baseline to beat (measured, this machine unless noted)

| Workload | raminfer | llama.cpp | Status |
|---|---:|---:|---|
| Qwen3.5-0.8B Q8_0 pp512 / tg128 (`-t 4`, ABBA) | 370.37 / 51.85 t/s | 227.49 / 44.82 | +62.8% / +15.7% (`BENCHMARKS.md`) |
| Qwen3.5-0.8B Q4_K_M pp512 / tg128 (`-t 4`, ABBA) | 465.69 / 71.56 t/s | 340.84 / 56.51 | +36.6% / +26.6% (`BENCHMARKS.md`) |
| Qwen3.5-4B Q4_K_M pp512 / tg128 (`-t 4`, ABBA) | 70.14 / 13.33 t/s | 49.34 / 11.90 | +42.2% / +12.1% (`BENCHMARKS.md`) |
| Nanbeige4.3-3B Q4_K_M pp512 / tg64 (`-t 4`, ABBA) | 39.57 / 9.53 t/s | 27.20 / 8.76 | +45.5% / +8.8% (`BENCHMARKS.md`) |
| Bonsai 27B PQ2_0 pp64 / tg32 (`-t 4`, ABBA) | 15.85 / 5.70 t/s | 8.37 / 3.23 | +89.3% / +76.7% (`BENCHMARKS.md`) |
| Bonsai 27B PTQ1_0 pp64 / tg32 (`-t 4`, ABBA) | 17.86 / 5.70 t/s | 2.07 / 1.77 | 8.6x / 3.2x (`BENCHMARKS.md`) |
| Qwen3-30B-A3B (MoE > RAM) pp64 | 64.6 | 9.8 | 6.6x (`progress.md`) |
| Qwen3-0.6B Q8_0 RTX 4050 tg128 | 231 | 214 | +8% (`progress.md`) |
| Qwen3-8B Q4_K_M RTX 4050 pp512 | 1015 | 2001 | -49% (open) |
| Qwen3-ASR 0.6B, 7.9 s English | 0.99 s (~8x real time) | not measured | new |

The first six rows are fresh ABBA medians from `scripts/bench_ab.py` (2026-12-18/19, `BENCHMARKS.md`, against `tools/prism_cpu/llama-bench.exe`, no MTP speculation); remaining rows are copied from `progress.md` until re-measured on matching hardware.
