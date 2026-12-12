# nanovk

**Zero-dependency Zig 0.16 + Pure-Vulkan BDA (`VK_KHR_buffer_device_address` + `VK_KHR_cooperative_matrix`) + Optional Dual-ANE (`libane.so`) local LLM inference engine and OpenAI/Ollama SSE server — running one unified native binary across Apple Silicon (Linux/Asahi), AMD RDNA 4 (Mesa RADV), NVIDIA RTX (Discrete VRAM + PCIe), and Intel Arc Xe3 and Xe-LPG (Mesa ANV).**

`nanovk` compiles into a single self-contained native binary with **126 embedded compute shader variants**, zero Vulkan descriptor sets, hardware `VK_KHR_cooperative_matrix` (`simd_matrix_fmadd32` on Apple G13D, Wave32 WMMA on AMD RDNA 4, Tensor Cores on NVIDIA RTX Ampere through Blackwell, and `8x16x16` BF16 XMX + native `SIMD16` on Intel Xe3), SIMD16 ALU kernels on Intel Xe-LPG, pre-recorded reusable Vulkan command buffers, continuous multi-slot GPU micro-batching (`1..8` concurrent requests with isolated per-slot VRAM state), automatic full-VRAM or hybrid VRAM + pinned-RAM slab allocation with a **multi-slab 64-bit BDA `HotExpertCache`** for discrete GPUs, asymmetric concurrent Dual-ANE (`accel0` + `accel1`, 370 H13J handles) prefill offload + `C=16` Chunkwise WY GatedDeltaNet on Apple Silicon, symmetric **Q8_0 KV cache** with **GQA 8-Head Shared Split-KV FlashDecoding** (up to **128 splits** on high-SM discrete GPUs and **Apple G13D `16×16×16` `coopmat` FlashDecoding** for `16K–128K` contexts), an **8-slot rolling `PrefixCache`** plus a **2-slot pinned-RAM KV Archive** (instant 12-30 ms session switching), and a native Zig OpenAI + Ollama HTTP/SSE/NDJSON server (Tiktoken BPE tokenizer, ChatML/thinking/XML tool-calling, GPU top-K candidate compaction, 1-submit fused speculative MTP verify+draft, O(1) hash-chained multi-length suffix prompt-lookup across the full context, exact rejection sampling, and optional stateless zero-retention mode via `--no-prefix-cache`) with zero Python runtime dependencies.

---

## Multi-Vendor Cross-Platform Summary (`v0.9.0`)

One pure-Vulkan binary running **Qwen4-35B-A3B** (Q4 MoE + Q8_0 KV) and **Inkling-2-Mini** (NVFP4/MXFP8 MoE) across **all four GPU vendors** (5 architectures) on Linux:

![nanovk v0.9.0 Multi-GPU Comparison](docs/images/qwen4_multi_gpu_comparison.svg)

| Workload (`Qwen4-35B-A3B`) | NVIDIA RTX 5090 32 GB (Full VRAM) | Apple M1 Ultra 64 GB (UMA + Dual-ANE) | AMD RX 9060 XT 16 GB (Mesa RADV Wave32) | Intel Arc B390 23 GB (Xe3 / Mesa ANV) | NVIDIA RTX 3070 Ti 8 GB (VRAM + PCIe 4.0) |
|---|---:|---:|---:|---:|---:|
| **512-Token Prefill (`S=512` `coopmat`)** | **7,811.0 tok/s** (`65.6 ms` Tensor) | **1,088-1,092 tok/s** (Dual-ANE) / `862.0` (GPU) | **1,641.5 tok/s** (`311.9 ms` WMMA) | **1,021.5 tok/s** (`501.2 ms` BF16 XMX) | **789.1 tok/s** (`648.8 ms` Tensor) |
| **Live SSE File Edit (`O(1)` Suffix Lookup)** | Supported (`--no-prefix-cache` optional) | **171.3 tok/s** (`ng=378/35`, `100%` acc) | **129.4 tok/s** (`ng=1424/133`, `98.4%`) | **46.0 tok/s** (`pi` SSE, `spec=97.6%+`) | **45.8 tok/s** (`ng=112/13`, `86.3%` acc) |
| **Live HTTP Codegen / Ollama JSON (`Q8_0` KV)** | **348.4 tok/s** JSON / **314.5** Code | **112.1 tok/s** Ollama / **109.8** Code | **98.4 tok/s** (`hot=99.5%`, `64K` ctx) | **48.6 tok/s** JSON / **46.0** `pi` SSE | **59.4 tok/s** JSON / **50.8** multi-turn |
| **Live/GPU Continuous Micro-Batching (`B=8`)** | **476–783 agg tok/s** (`23.0 GiB`, 8× 32K) | Supported (`--max-batch-slots 1..8`) | Supported (`--max-batch-slots 1..8`) | **33.6 → 80.7 agg tok/s** (`B=1..8`) | Supported (`--max-batch-slots 1..8`) |
| **CLI Built-in MTP (peak exact parity)** | **361.9 tok/s** (`g=1`, `99.2%` acc) | **110.3** BF16 / **106.4** Q8 (`512/512`) | **78.7 tok/s** (`g=1`, `+9.2%`, `hot=96.6%`) | **44.1 tok/s** (`g=2`) / **41.3** (`g=1`) | **52.8 tok/s** (`g=1`, `hot=60.2%`) |
| **CLI Plain `S=1` Decode (pre-rec CB)** | **233.1 tok/s** (`4.29 ms/tok`) | **82.9** BF16 / **81.4** Q8 (`11.97 ms`) | **62.9 tok/s** (`+7.9%`, `hot=96.8%`) | **30.3 tok/s** (`29.7 ms` = **92%** BW) | **48.5 tok/s** (`20.6 ms/tok`) |
| **Long-Ctx Q8_0 Decode (GQA Split-KV)** | **204-253 / 151-166 / 131-137 tok/s** (`45K / 84K / 114K`) | **77.8 / 88.3 tok/s** (`17K–20.5K`) · **64.3–73.6** (`40.6K`) | **75.9 / 58.5 tok/s** (`11.3K` OpenCode) | **620.8 tok/s** `3.1K` `pi` prefill (`4.98 s`) | **43.5 tok/s** @ `10.2K` ctx |
| **KV Archive & Rolling PrefixCache** | **296.2 ms** `84.5K` rewind (**96.5x**) | **12.4 ms** restore (`21.1K`) · **1.06 s** `40K` rewind (**71.5x**) | **22.0 ms** save (`11.6K` tok / `127 MiB`) | **4.4 ms** save (`3.1K` tok / `33.9 MiB`) | **29.6 ms** restore (`10.2K` tok) |
| **Inkling-2-Mini Markov MTP / Serve** | **105.3 tok/s** pf / **21.2** gen (8.2 GiB hybrid) | **112.1 / 40.8 tok/s** (`256/256` exact) | **42.1 / 36.6 tok/s** (`256/256`, `hot=98.9%`) | **62.4** (`S=8`) / **26.1** (`S=1`, `16/16`) | Supported (hybrid VRAM + NVFP4/MXFP8 cache) |
| **Sustained Memory Bandwidth (BDA)** | **1,722.4 GB/s** (96.1% GDDR7) | **719.1 GB/s** (89.9% UMA) | **316.3 GB/s** (98.8% GDDR6) | **113.9 GB/s** (`HOST_CACHED`/`WC` UMA) | **557 GB/s** GDDR6X + PCIe 4.0 x16 |

---

## Apple M1 Ultra Benchmarks (`G13D C0`, 64 GB UMA, Omarchy Linux)

All throughput numbers were measured end-to-end on Linux (`linux-asahi`, Mesa Borealis Vulkan ICD, `AGX_HOIST_ADDR=1 AGX_SMART_WAITS=1`) with **100% bit-exact greedy parity** verified between plain decode (`S=1`) and speculative MTP / hybrid suffix-lookup decode (`GEN == MTP`) in both BF16 KV and Q8_0 KV modes.

| Model & Workload | `nanovk` v0.9.0 | Baseline Comparison | Speedup | Parity / Accuracy |
|---|---:|---|---:|---|
| **Qwen4-35B-A3B** Live SSE File Edit (`temp=0.0`/`0.6`, 96K Q8 KV) | **171.3 / 171.1 tok/s** (`5.84 ms/tok`) | `mlx-lm` Qwen4 MTP (`18.17 tok/s`) | **9.43x** | `100%` spec accept (`ng=378/35`), lossless rejection |
| **Qwen4-35B-A3B** Live SSE Long-Distance File Edit (`8,329` ctx, Q8 KV) | **125.96 tok/s** (`7.94 ms/tok`) | `v0.3.0` 4K window (missed) | **~1.20x** | `98.4%` spec accept (`ng=369/35`, ~7.8K tokens back) |
| **Qwen4-35B-A3B** Live `:8098` Ollama `/api/chat` & OpenAI SSE Code (`96K` Q8 KV) | **112.1 tok/s** Ollama / **109.8** Code | `v0.1.0` server (`66–72 tok/s`) | **1.55x–1.70x** | `HOST_CACHED` UMA speeds CPU scratch/logit reads; exact `read_file` XML |
| **Qwen4-35B-A3B** CLI Built-in MTP (`gamma=1`, 512 tok, pre-rec CB) | **110.26 tok/s** (BF16) / **106.37** (Q8) | `mlx-lm` Qwen4 MTP (`18.17 tok/s`) | **6.07x** | **512/512 exact** (`GEN == MTP` in Q8 & BF16) |
| **Qwen4-35B-A3B** Long-Ctx Q8_0 Decode (`17.2K–20.5K` ctx, G13D `coopmat`) | **77.81 tok/s** (`17.2K`) / **88.29** (`20.5K`) | `v0.4.0` 18.3K (`41.96`) / `v0.7.0` (`64.72`) | **1.85x / 1.20x** | `16×16×16` GQA-8 Split-KV `coopmat` (128 splits), 3/3 needle exact |
| **Qwen4-35B-A3B** Long-Ctx `40.6K` Q8_0 & `25.6K` BF16 Decode (128-Split) | **64.3–73.6 tok/s** (`40.6K` Q8) / **76.15** (`25.6K` BF16) | Scalar 40K (`42.1–47.3 tok/s`) | **1.46x–1.60x** | `10× FullAttn 40K S=2`: `16.49 → 6.12 ms` (**2.69x**), 3/3 recall |
| **Qwen4-35B-A3B** Long-Ctx Q8_0 Prefill (`21,071` tok, `cached=0`, 370 ANE) | **701.4 tok/s** (`30.09 s` end-to-end) | `v0.7.0` (`34.04 s`) / `v0.5.0` (`38.04 s`) | **1.13x / 1.26x** | Dual-ANE Q/gate/o_proj + `C=16` WY GDN + 128-bit MoE/FlashAttn |
| **Qwen4-35B-A3B** Incremental Tool-Call Prefill (`44` tok @ `17.7K` ctx) | **370 ms** (`uma_cutoff=24`) | `v0.7.0` (`422 ms`, `uma_cutoff=64`) | **1.14x** | Routes `25..64`-tok remainders to coopmat `prefillChunk` |
| **Qwen4-35B-A3B** 8-Slot PrefixCache `40K` Rewind & `21K` Archive Restore | **1,062 ms** `40K` rewind / **12.4 ms** `21K` restore | Cold `40K` (`76.0 s`) / `21K` (`38.2 s`) | **71.5x / 104x** | Rolling 8-slot checkpoints + pinned-RAM KV archive (`366.6 ms` 21K TTFT) |
| **Qwen4-35B-A3B** CLI DFlash2 Block-8 Drafter (`p_min=0.85, max_d=2`) | **87.75 tok/s** (`2.22 tok/rd`) | M4 initial DFlash2 (`68.49 tok/s`) | **1.28x** | `512/512` exact (`max_d=7`), `sel=0.093 ms/rd` |
| **Qwen4-35B-A3B** Plain `S=1` Decode (512 tok, pre-rec CB) | **82.90 tok/s** (BF16) / **81.39** (Q8) | M2 initial Vulkan (`60.94 tok/s`) | **1.36x** | `S=1/S=2: 11.97/15.93 ms`, 16/16 `S=8`, 13/13 `commitSpec` |
| **Qwen4-35B-A3B** Dual-ANE 50/50 + GPU `S=512` Prefill (370 handles) | **1,088-1,092 tok/s** (`468.9-472.3 ms`) | `v0.7.0` (`1,013.7`) / GPU `S=16` (`192.8`) | **5.66x** | `next_tok=271`, `C=16` WY GDN `-24.4%`, `10x AttnFlash(4K)` `96.94 ms` |
| **Qwen4-35B-A3B** Cold Load (`96K` Q8 KV + MTP + 370 ANE, mmap PLE) | **7.99 s** server / **5.68 s** CLI | `mlx-lm` (`~27 s`, `31.49 GiB`) | **~3.4x faster** | Exact `>= 64 MiB` + `128 MiB` slabs (`1.05 GiB` KV @ 96K) |
| **Inkling-2-Mini** Markov MTP (`gamma=4`, 256 tok) | **112.09 tok/s** (`8.92 ms/tok`) | `omarchy-mlx` (`32.35 tok/s`) / `llama.cpp` (`13.58 tok/s`) | **3.46x / 8.25x** | 256/256 exact (`100%` accept) |
| **Inkling-2-Mini** Plain `S=1` Decode (256 tok) | **40.79 tok/s** (`24.51 ms/tok`) | `llama.cpp` Vulkan (`13.58 tok/s`) | **3.00x** | 64/64 exact vs MLX (`cos=0.99996`) |
| **UMA Sustained Bandwidth** (`512 MiB x 20` BDA) | **719.1 GB/s peak** (`709.0 GB/s` mean) | 800 GB/s M1 Ultra theoretical | **89.9% peak** | Exceeds M1 Ultra SLC |

---

## AMD RDNA 4 Discrete GPU Benchmarks (RX 9060 XT 16 GB, Mesa RADV 26.2.5)

Measured on Arch/Omarchy Linux (`valimo`: Threadripper PRO 3995WX, 62 GiB RAM, **AMD Radeon RX 9060 XT 16 GB** Navi 44 / `RADV GFX1200`, ~10.6 GiB free VRAM with desktop running, ReBAR enabled).

| Model & Workload | Prior `amd-rdna4` | Unified `main` `v0.7.0` | Gain | Notes |
|---|---:|---:|---:|---|
| **Qwen4-35B-A3B** GPU-only `S=512` Prefill (`TILE_T=16`/`BM=128` WMMA) | 1,511.8 tok/s (`338.7 ms`) | **1,616.2–1,641.5 tok/s** (`311.9 ms`) | **+8.6%** | `next_tok=271`, 5,566 hot slots (`9.17 GiB`) |
| **Qwen4-35B-A3B** Live SSE File Edit (`temp=0.0`, 1,600 tok, 64K Q8 KV) | 121.45 tok/s | **129.39 tok/s** | **+6.5%** | `spec=98.4%`, `ng=1424/133`, `hot=97.5%`, KV archive 41 MiB in `6.0 ms` |
| **Qwen4-35B-A3B** Live SSE Hot Codegen (`temp=0.6`, 384 tok, 64K Q8 KV) | 91.83 tok/s | **98.38 tok/s** | **+7.1%** | 1-submit fused MTP, `spec=85.3%`, `hot=99.5%`, 5,091 slots (`8.39 GiB` / 3 slabs) |
| **Qwen4-35B-A3B** Live `pi` CLI Tool Call + Thinking (`--thinking low`) | 63.4 / 61.4 tok/s (`8.60 s`) | **80.11 / 57.66 tok/s** (`6.77 s`) | **1.27x** | `2,240/4,313` prefix cached, exact values |
| **Qwen4-35B-A3B** Live `opencode` CLI Tool Call (`11.3K` ctx) | 60.4 / 54.7 tok/s | **75.89 / 58.47 tok/s** | **+25.6%** | `8,692/11,339` cached (`3.19 s` pf), KV archive 126.9 MiB in `22.0 ms` |
| **Qwen4-35B-A3B** Live SSE XML Tool Call (`read_file`) | 67.76 tok/s | **67.07 tok/s** (`1.38 s`) | — | Exact `finish=tool_calls` JSON args |
| **Qwen4-35B-A3B** CLI Built-in MTP (`gamma=1`) / Plain `S=1` (pre-rec CB) | 72.04 / 57.47 tok/s | **78.68 / 62.93 tok/s** | **+9.2% / +7.9%** | `hot=96.6–96.8%` across 3 slabs (`4,562–4,820` slots) |
| **Inkling-2-Mini** Markov MTP (`gamma=1` / `gamma=4`, 256 tok) | 36.46 / 30.37 tok/s | **42.11 / 39.07 tok/s** | **+15.5% / +28.6%** | **256/256 exact** `GEN == MTP`, `hot=98.0–98.9%` (`9.26 GiB`) |
| **Inkling-2-Mini** Plain `S=1` Decode (256 tok) | 34.60 tok/s | **36.64 tok/s** | **+5.9%** | `hot=98.0%+` (multi-slab NVFP4 `HotExpertCache`) |
| **VRAM Sustained Bandwidth** (`512 MiB x 20` BDA) | — | **316.3 GB/s** | — | 98.8% of 320 GB/s GDDR6 bus |

---

## NVIDIA Blackwell Full-VRAM Benchmarks (RTX 5090 32 GB)

Measured on Linux x86_64 with a single **NVIDIA GeForce RTX 5090 32 GB** (Blackwell SM 120, 170 SMs, 1,792 GB/s GDDR7, 96 MB L2). With `>= 20 GiB` free VRAM, `nanovk` automatically places all 40 trunk MoE layers, MTP, Q8_0 KV cache, and BF16 logits directly in `DEVICE_LOCAL` VRAM while keeping Layer-1 51B Per-Layer Embeddings zero-copy `mmap`-backed with background page warmup:

| Model & Workload (`Qwen4-35B-A3B`, Full VRAM) | Initial Port (`v0.5.0`) | Unified `main` (`v0.9.0`) | Gain / Notes |
|---|---:|---:|---|
| **GPU-only `S=512` Prefill (`coopmat` Tensor Core)** | 2,188.7 tok/s (`NO_COOPMAT`) | **7,811.0 tok/s** (`65.55 ms`) | **3.57x**, `BK=64` 8-sg GEMM + 1,024-WG `gdn_delta_p`, `next_tok=271`, `cos=0.9709` |
| **CLI Built-in MTP (`gamma=1`, 511 tok, pre-recorded CBs)** | 219.15 tok/s (`9.01 ms/rd`) | **361.92 tok/s** (`2.76 ms/tok`) | **+65.1%**, `verify=5.47 ms/rd`, `99.2%` accept, `255/255` exact parity |
| **CLI Plain `S=1` Decode (511 tok, pre-recorded CBs)** | 141.49 tok/s (`7.07 ms/tok`) | **233.12 tok/s** (`4.29 ms/tok`) | **+64.8%**, fused `rmsnorm_gated` + zero-record ping/pong CBs |
| **Live Long-Ctx Q8_0 Decode (`37K-51K` / `84K` / `112K-114K` ctx)** | 70-94 / 46-61 / 37.9 tok/s (`v0.7.0`) | **204-253 / 151-166 / 131-137 tok/s** | **2.7x-3.6x**, 128-split SDPA + overlapped K/V loads (`128K` Q8_0 KV, `21.9 GiB` VRAM) |
| **Live `84.5K` 1-Turn Agent Rewind / Retry (8-Slot PrefixCache)** | 28,592 ms (`cached=0`, `v0.7.0`) | **296.2 ms TTFT** (`cached=84,308`) | **96.5x faster TTFT**, 8-slot rolling checkpoints + `17..48`-tok Split-KV routing |
| **Multi-Slot GPU Batching (`qwen4-multibatch-bench`, 8 distinct prompts)** | - | **233.0 / 381.7 / 490.5 / 549.7 agg tok/s** | `B=1 / 2 / 4 / 8` (`4.29 / 5.24 / 8.15 / 14.55 ms/step`), `100%` parity at `B=1,2,4` |
| **Live Concurrent HTTP (`--max-batch-slots 8`, 8x 32K Q8_0 KV)** | - | **476.3 agg tok/s** (mixed distinct) / **783.3 agg tok/s** (`B=8` dedup) | `23.0 GiB / 32.6 GiB` VRAM, OpenAI+Ollama mix, `0` cross-slot leaks |
| **Live Concurrent HTTP Scaling (`B=1 / 2 / 4 / 8`, 128 tok/user)** | - | **219.8 / 392.0 / 587.0 / 783.3 agg tok/s** | `219.8 / 196.0 / 146.7 / 97.9 tok/s/user` end-to-end incl. prefill |
| **Live Solo Ollama `/api/chat` JSON & OpenAI SSE Codegen (stateless MTP)** | - | **348.4 tok/s** JSON / **314.5 tok/s** Code | `--no-prefix-cache`, `cached=0`, full GPU+host scrub |
| **Inkling-2-Mini Live Serve (`8.2 GiB` hybrid VRAM + PCIe x8)** | `16-25` pf / `9-13` gen | **105.3 tok/s** pf / **20.1-21.2 tok/s** gen | `S=256` CSR L1-cached MoE + dual NVFP4/MXFP8 hot cache + GPU top-K; `535 ms` `2.46K` archive TTFT (**48.1x**) |
| **VRAM Sustained Bandwidth (`membw 512 20`)** | - | **1,722.4 GB/s** | **96.1%** of 1,792 GB/s GDDR7 |

---

## NVIDIA Discrete GPU Benchmarks (RTX 3070 Ti 8 GB, PCIe 4.0 x16)

Measured on Arch/Omarchy Linux (`roihu`: x86_64, 64 GiB RAM, **NVIDIA GeForce RTX 3070 Ti 8 GB** Ampere, ~4.2–5.5 GiB free VRAM with desktop running) — fitting a **20.03 GiB** 35B MoE model + 32K Q8_0 KV cache + 968 dynamic hot experts inside an 8 GB VRAM card:

| Model & Workload (`Qwen4-35B-A3B`, 8 GB VRAM) | `v0.7.0` Measured | Notes |
|---|---:|---|
| **GPU-only `S=512` Prefill (`coopmat` Tensor Core)** | **789.1 tok/s** (`648.8 ms`, **+8.1%**) | `BK=64` `qmm_affine8_gemm_p` + 256-WG `gdn_delta`, `next_tok=271`, **`cos=0.9799`** |
| **CLI Built-in MTP (`gamma=1`, 128 tok, pre-rec CB)** | **52.82 tok/s** (`18.9 ms/tok`) | 128/128 bit-exact vs `v0.6.0`, `accept=76.4%`, `hot=60.2%` (1,450 slots / `2.39 GiB`) |
| **CLI Plain `S=1` Decode (pre-rec CB)** | **48.54 tok/s** (`20.6 ms/tok`) | `81x HC S=1/S=2: 1.49 / 1.64 ms`, `30x GDN: 2.62 ms`, `10x FullAttn: 0.68 ms` |
| **Live `:8098` Ollama `/api/chat` JSON & Multi-Turn (`32K` Q8 KV)** | **59.43 tok/s** JSON / **50.8** multi-turn | Exact `{"ok": true, "city": "Paris"}` + `thinking`, `spec=96.0%`, 1,265 hot slots (`2.08 GiB`) |
| **Live `:8098` SSE File Edit (`PromptLookupIndex`)** | **45.84 tok/s** | `spec=86.3%`, `ng=112/13` suffix lookup hits, exact edit |
| **Live `:8098` OpenCode `13K` / `10.2K` Context Decode** | **43.5 tok/s** (`554 ms` prefill) | GQA 8-Head Shared Split-KV (`+45%` vs 16-WG SDPA at 12K+ ctx) |
| **Live `:8098` 2-Slot KV Archive Restore (`13K` / `10.2K` / `2.1K`)** | **29.6 ms** (`10.2K`) / **26.6 ms** (`2.1K`) | `54x` faster TTFT (`25.7 s -> 476 ms` on 13K OpenCode switch), exact recall |
| **Cold Load (`32K` Q8_0 KV + MTP, mmap PLE)** | **5.60 s** CLI / **6.75 s** server | `2.22 GiB` VRAM core + `2.39 GiB` HotExpertCache + `17.81 GiB` pinned RAM (140 slabs) |

---

## Intel Xe3 Integrated GPU Benchmarks (Arc B390 Panther Lake, Mesa ANV 26.2.5)

Measured on Arch/Omarchy Linux (`tuli`: ASUS ExpertBook B9406CAA, Intel Core Ultra X7 358H, **Intel Arc B390** Panther Lake / Xe3 iGPU, 30.6 GiB LPDDR5x UMA, `22.97 GiB` ANV `DEVICE_LOCAL` heap, `ttm.pages_limit=6291456` [24 GiB], plugged in `AC=1`).

| Model & Workload (Intel Xe3 / Arc B390) | Initial Baseline (`AC=1`) | Unified `main` `v0.7.0` (`AC=1`) | Gain / Notes |
|---|---:|---:|---|
| **Qwen4-35B-A3B** GPU-only `S=512` Prefill (`8x16x16` BF16 XMX) | 657.2 tok/s (`779.1 ms`) | **1,001.1–1,021.5 tok/s** (`501.2–511.4 ms`) | **+55.4%** peak (`S=16x32`: **`159.9 tok/s`**, `10x AttnFlash(4K)`: `76.3 ms`), `next_tok=271`, `cos=0.9683–0.9693` |
| **Qwen4-35B-A3B** `30x GDN delta+rmsn` (Prefill `S=512`) | 77.9 ms (sequential) | **27.0–28.3 ms** (chunkwise WY XMX) | **2.8x–2.9x faster** (`qwen4_gdn_chunk_xmx`: `1.58–1.81 ms` vs `4.77–7.94 ms` seq) |
| **Qwen4-35B-A3B** `40x MoE grp+gate_up` + `down_gemm` (`S=512`) | 233.0 + 111.0 ms | **125.3–130.5 + 73.3–73.9 ms** (`TILE_T=32`) | **-145 ms** (**1.73x faster** MoE via `TILE_T=32` SIMD16 Gate+Up, `sW0/sW1` Down, `uvec4` SLM) |
| **Qwen4-35B-A3B** `10x FullAttention` (`S=512`, Q8_0 KV) | 57.0 ms | **40.0–41.4 ms** | **-29%** (GQA-4 shared `Br=16` XMX FlashAttn, 2x fewer K/V loads, per-head rescale skip, `SG_BARRIER()`) |
| **Qwen4-35B-A3B** Live `:8098` Server (`pi` SSE + Ollama JSON, `32K` Q8 KV) | 10.41 s ready | **45.95 tok/s** (`pi`) / **48.59 tok/s** (Ollama JSON) | `3,092`-tok `pi` prefill **`4.98 s`** (`620.8 tok/s`), `kv-archive` `33.9 MiB` in `4.4 ms`, `spec=97.6–100%` |
| **Qwen4-35B-A3B** Multi-Slot GPU Batching (`qwen4-multibatch-bench`) | — | **33.6 / 55.2 / 71.2 / 80.7 agg tok/s** | `B=1 / 2 / 4 / 8` (`29.74 / 36.24 / 56.21 / 99.13 ms/step`, pre-recorded CBs, `B=1` **~92%** of 113 GB/s roofline) |
| **Qwen4-35B-A3B** CLI Built-in MTP (`gamma=1` / `gamma=2`, 128 tok) | 38.56 / 36.08 tok/s | **41.1–41.3 / 41.4–44.1 tok/s** | `gamma=2` **+22.3%** peak (`77.0%` accept, `2.54 tok/rd`); `gamma=1` `81.4%` accept (pre-recorded CB) |
| **Qwen4-35B-A3B** CLI Plain `S=1` Decode (128 tok, Q8_0 KV) | 29.13 tok/s (`34.33 ms/tok`) | **29.5–30.3 tok/s** (`33.0–33.9 ms/tok`) | `29.74–30.93 ms` kernel = **88–92%** of `113 GB/s` LPDDR5x UMA roofline |
| **Qwen4-35B-A3B** Batched Verify (`S=1 / 2 / 3 / 4 / 8 / 16`) | `35.6 / 37.2 / 41.9 / 51.0 / 87.9 / 162.8 ms` | **`30.9 / 34.8 / 40.8 / 48.9 / 74.1 / 103.6 ms`** | `S=8` **-15.7%** (`9.26 ms/tok`), `S=16` **-36.4%** (`159.9 tok/s` `S=16x32`) via `SIMD16` HC/MoE + `S>=8` XMX |
| **Inkling-2-Mini** `S=1` / `S=4` / `S=8` Profile | 25.9 / 47.7 / 60.6 tok/s | **25.8–26.1 / 50.9–51.3 / 60.6–62.4 tok/s** | `16/16` `S=8` parity, `13/13` `Rewind(keep=3)` parity (`15.53 GiB` / 66 slabs) |
| **UMA Sustained Bandwidth** (`512 MiB x 20` BDA) | 113.2 / 113.9 GB/s | **113.2 GB/s** (`HOST_CACHED`) / **113.9 GB/s** (`WC`) | `99.4–104.0 GB/s` on battery (`AC=0`) |
| **Affine8 `S=512` XMX Microbench** (`M=4096, K=2048`) | 2.61 ms (`3.30 TFLOPS`, `AC=0`) | **1.57–1.68 ms** (**5.11–5.46 TFLOPS**, `AC=1`) | **7.8x–9.4x** over scalar `S8`; all **7/7** Qwen4 XMX shaders pass `nanovk xmx-test` (`cos >= 0.999995`) |

### Key Intel Xe3 / Mesa ANV Engineering Notes

1. **Native Xe3 `SIMD16` Selection (`createPipelineSubgroup16` / `force32`):** Mesa ANV on Xe3 reports `subgroupSize=32` with `min=16..max=32`. `vk_ctx.zig` forces `requiredSubgroupSize = 32` for SIMD32-assumed kernels and selects native Xe3 **`SIMD16`** (`createPipelineSubgroup16()`) for both prefill (`qwen4_moe_gate_up_gemm_xmx`, eliminating GRF spills) and decode (`qmm_affine8{,_s2,_s3}`, `qwen4_moe_gate_up_xmx16`, streaming 1-`uvec4` expert-dedup `qwen4_moe_gate_up_s2_xmx16` for `S=2..7`, 128-bit `uvec4` `qwen4_moe_down_fused_xmx16`, and 128-bit `uvec4` HyperConnection `qwen4_hc_norm_down_xmx16` / `qwen4_hc_up{,_s2,_s3}_xmx16`), pushing `S=1` decode to ~88.3% of LPDDR5x bandwidth (`30.93 ms` kernel / `30.27 tok/s` CLI), `MTP gamma=1` to `41.31 tok/s`, and `MTP gamma=2` to **`44.12 tok/s`**.
2. **Native BF16 `8x16x16` XMX Prefill (`TILE_T=32` MoE + GQA-4 FlashAttn + Zero-Unpack `uvec4` SLM):** Nine `8x16x16` BF16 XMX prefill shaders (`*_xmx.comp`) are auto-selected when `!has_coop_mat_16x16 && has_coop_mat_8x16 && has_coop_mat_bf16`: direct 128-bit `uvec4` loads with `gl_CooperativeMatrixLayoutColumnMajor`, 128-bit `uvec4` packed dequant stores into `< 24 KiB` SLM (2 WGs/Xe-core in 48 KiB SLM), `BK=64` matching `group_size=64`, **`TILE_T=32`** expert grouping (`qwen4_moe_group_xmx` cutting redundant MoE weight reads ~30% at `S=512` and accelerating `S >= 8` verify/PromptLookup), **GQA-4-head shared `Br=16` FlashAttention** (`qwen4_attn_flash_xmx`, 256 threads / 4 heads × 16 queries cutting K/V loads & Q8_0 dequants 2x with per-head rescale skip), and subgroup-private `SG_BARRIER()` epilogues.
3. **Chunkwise WY XMX GatedDeltaNet Prefill (`C=32`) & Overlapped 512-Token PLE Prefetch:** Two-pass `qwen4_gdn_wy_prep_xmx` (parallel block-2x16 lower-triangular inversion in 15 parallel steps + XMX `M10`, `0.50 ms`) and `qwen4_gdn_chunk_xmx` (`[32_dv, 128_dk]` FP32 state in 8 XMX accumulators in `23.6 KiB` SLM, `1.08–1.24 ms`) replace sequential token recurrence for `S >= 64`. `PleMmapTable.lookupChunk512()` submits one deep `MADV_WILLNEED` wave per 512-token chunk and `server.zig` overlaps the next chunk's NVMe PLE prefetch with the async GPU prefill submit.
4. **UMA Slab Packing, Xe3 Register Budget & Linux TTM Limit:** Exact-sizing `>= 64 MiB` UMA tensors + `128 MiB` pack slabs in `weights.zig` saves `8.81 GiB` on Inkling-2-Mini (`24.53 -> 15.72 GiB`) and `3.30 GiB` on Qwen4-35B-A3B (`23.50 -> 20.20 GiB`). Holding multi-`uvec4` prefetches live across XMX DPAS loops or SIMD32 `moe_*_s2` dedup spills GRFs on Xe3 (verified slower via A/B tests and avoided), while streaming 1-`uvec4` `SIMD16` `qwen4_moe_gate_up_s2_xmx16` (`S=2..7`) + `TILE_T=32` XMX MoE (`S >= 8`) stays spill-free. On 30 GiB Linux laptops, `ttm.pages_limit=6291456` (24 GiB) unlocks the full `22.97 GiB` ANV heap.

---

## Intel Xe-LPG Integrated GPU Benchmarks (Arc Graphics Meteor Lake, Mesa ANV 26.3.1)

Measured on Arch/Omarchy Linux (`liekki`: Framework Laptop 13 Intel Core Ultra Series 1, Intel Core Ultra 7 165H, **Intel Arc Graphics (MTL)** Meteor Lake Xe-LPG iGPU without XMX, 93 GiB DDR5 UMA, `70.29 GiB` ANV `DEVICE_LOCAL` heap / `63.26 GiB` available, plugged in `AC=1`).

### Qwen4 prompt and verification updates

On Xe-LPG with the SIMD16 ALU path active, the single-request server, `qwen4-gen` and `qwen4-mtp` process 32–512 prompt tokens in one prefill call. Longer prompts use successive chunks of up to 512 tokens. Short tails still use batches of up to 16. The CLI reserves the final token for a single-token projection when exporting logits.

With Q8 KV, MTP enabled and prefix caching disabled, median local HTTP latency for a 64-token prompt fell from 780.5 ms to 357.7 ms. Each build served four requests to `/v1/completions` with `" hello"` repeated 64 times, `temperature=0` and `max_tokens=1`. The gain applies to prompts that now cross the prefill threshold. Both builds already used large chunks for long prompts.

Verification now uses the single-token SIMD16 HyperConnection reduction order and FP32 affine8 projections through 16 tokens. Partial commits replay the same GatedDeltaNet kernel as verification. The results below compare ReleaseFast builds on the same laptop with BF16 KV and the built-in short sequence. These are individual runs, and power limits can affect the timings.

| `qwen4-batch-test` | Previous (`3db6be9`) | Updated |
|---|---:|---:|
| Eight-token verification vs sequential | 14/16 | 16/16 |
| Rollback keeping three tokens vs sequential | 9/13 | 13/13 |
| Two-token verification including commit | 63.31 ms | 56.75 ms |
| Eight-token verification including commit | 163.10 ms | 138.21 ms |
| Sixteen-token verification including commit | 254.17 ms | 270.78 ms |

The same parity checks passed with Q8 KV. Both formats also matched 20/20 predictions when alternating full and partial two-token commits. On a 23-token Q8 prompt, single-draft MTP matched all 128 generated IDs from plain decoding and measured 26.65 tok/s against 20.12 tok/s for plain decoding. These checks cover specific inputs. Larger prompt GEMMs still use FP16 partial sums and can change logits relative to sequential execution.

With eight concurrent slots and Q8 KV, aggregate throughput rose from 48.1 to 54.2 tok/s. The benchmark matched 128/128 predictions against solo decoding, up from 101/128.

**Experimental adaptive expert tiling.** Set `NANOVK_ADAPTIVE_MOE=1` to group expert work into 8-, 16- and 32-token tiles on the GPU. The fixed 32-token path remains the default. In alternating trials with 32, 64, 128 and 512 prompt tokens, both paths produced identical final logit hashes. Adaptive tiling showed no consistent throughput advantage. Check the tile coverage and time both paths on the target machine with the following commands.

```bash
./zig-out/bin/nanovk qwen4-batch-test "$MODEL_DIR"
NANOVK_KV_Q8=1 ./zig-out/bin/nanovk qwen4-batch-test "$MODEL_DIR"
NANOVK_ADAPTIVE_MOE=1 ./zig-out/bin/nanovk xmx-test
./zig-out/bin/nanovk qwen4-prefill-bench "$MODEL_DIR"
NANOVK_ADAPTIVE_MOE=1 ./zig-out/bin/nanovk qwen4-prefill-bench "$MODEL_DIR"
```

### Earlier Xe-LPG measurements (rounds 1–3)

| Model & Workload (`intel-mtl`) | Baseline (`SIMD32`) | Optimized (`SIMD16` + ALU Prefill) | Gain / Notes |
|---|---:|---:|---|
| **Qwen4-35B-A3B** GPU-only `S=512` Prefill (no XMX) | 65.9 tok/s (`7,767.7 ms`) | **390.3 tok/s** (`1,311.9 ms`) | **5.92x (+492%)** via SIMD16 hybrid FP16/FP32 ALU GEMMs + FlashAttn/Router/GDN ALU (`next_tok=271`, `cos=0.965`) |
| **Qwen4-35B-A3B** `10x FullAttention` + `40x MoE router` (`S=512`) | 413.2 + 45.4 ms | **102.2 + 8.6 ms** | **4.04x / 5.26x faster** (`f16vec4` `Bc=16` FlashAttn ALU `2.0x` vs FP32, `0:0`-spill Router GEMM ALU) |
| **Qwen4-35B-A3B** `30x GDN delta+rmsn` (Prefill `S=512`) | 268.1 ms (`SIMD32`, 123:236 spills) | **78.6 ms** (`qwen4_gdn_delta_p_alu`) | **3.41x faster** (lean SIMD16 prefill + separate fused-norm/multi-slot decode `gdn_delta_alu`, `cos=1.000000`) |
| **Qwen4-35B-A3B** `40x MoE grp+gate_up` + `down_gemm` (`S=512`) | 2,390.9 + 1,232.5 ms | **349.7 + 163.7 ms** (`TILE_T=32`) | **7.06x faster** MoE via SIMD16 hybrid FP16/FP32 `BK=32` `f16vec4` SLM (`0:0` spills, `~2.0 TFLOPS` sparse) |
| **Qwen4-35B-A3B** Live `:8098` End-to-End `1,440`-tok Prefill (`32K` Q8_0) | — | **299.4 tok/s** (`4.81 s` TTFT) | `5.20 s` ready, `Q8_0` FlashAttn ALU + NVMe PLE + MTP (`24.05 tok/s` gen, exact needle recall) |
| **Qwen4-35B-A3B** Live `:8098` SSE File Edit (`O(1)` Suffix Lookup) | — | **44.67 tok/s** (`spec=93.9%`) | **+28.7%** vs Pre-R2 (`34.71 tok/s`), `ng=234/25`, `32K` Q8_0 KV, exact edit |
| **Qwen4-35B-A3B** Live `:8098` SSE Codegen / Ollama JSON (`32K` Q8_0) | — | **24.07 tok/s** Code / **23.02** JSON | `0.64 s` TTFT (`spec=89.9%`), exact `{"ok": true, "city": "Paris"}` |
| **Qwen4-35B-A3B** CLI Built-in MTP (`gamma=1` / `gamma=2`, 128 tok, Q8_0) | 21.33 / 19.61 tok/s | **25.47 / 23.78 tok/s** | **`gamma=1` +19.4%** (`39.27 ms/tok`, `verify=70.6 ms`, `88.2%` acc); **`gamma=2` +21.3%** (`verify=93.8 ms`) |
| **Qwen4-35B-A3B** CLI Plain `S=1` Decode (128 tok, Q8_0 KV) | 17.05 tok/s (`58.64 ms/tok`) | **20.44 tok/s** (`48.93 ms/tok`) | **+19.9%** (`48.37 ms` kernel = **~94%** of `65.5 GB/s` DDR5 UMA roofline) |
| **Qwen4-35B-A3B** Batched Verify (`S=1 / 2 / 3 / 8 / 16`) | `55.5 / 72.9 / 103.8 / 255.0 / 458.4 ms` | **`48.4 / 62.2 / 73.1 / 176.1 / 249.5 ms`** | `S=3` **-29.5%**, `S=8` **-31.0%** (`14/16` parity, LM head `79.2 -> 10.6 ms`), `S=16` **-45.6%** (`64.1 tok/s`) |
| **Inkling-2-Mini** `S=1` / `S=4` / `S=8` Profile | 15.3 / 22.4 / 27.5 tok/s | **15.4 / 31.1 / 39.6 tok/s** | **`S=4` +38.8%, `S=8` +44.0%** (`64.9 / 128.8 / 201.9 ms`, `16/16` `S=8` & `13/13` `Rewind` parity, `0:0` spills across all 19 trunk shaders) |
| **Inkling-2-Mini** CLI Plain / Markov MTP (`gamma=1` / `gamma=4`, 256 tok) | 14.05 / 13.45 / 12.21 tok/s | **14.70 / 15.35 / 13.60 tok/s** | **+4.6% / +14.1% / +11.4%** (**256/256 bit-exact** `GEN == MTP`, `gamma=1` now beats plain at `77.8%` acc / `1.77 tok/rd`) |
| **UMA Sustained Bandwidth** (`512 MiB x 20` BDA) | — | **66.9 GB/s peak** (`65.5 GB/s` mean) | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` (`WC`), `subgroupSize=32 (range 8..32, force32=true)` |

### Intel Xe-LPG engineering notes from rounds 1–3

1. **Decoupling Native Intel `SIMD16` from Xe3 `XMX` (`use_simd16`) & Zero-Spill `S=1..16` Decode/Verify:** Meteor Lake Xe-LPG (`vendor 0x8086`, `minSubgroupSize=8..maxSubgroupSize=32`) lacks `VK_KHR_cooperative_matrix` (`cm16=false, xmx8x16=false, bf16=false`) and has 256-bit GRFs (half Xe3's 512-bit GRFs). Separating `use_simd16` from `use_xmx` in `qwen4.zig` and replacing Xe-LPG-spilling decode/verify shaders with zero-spill `SIMD16` variants (`qmm_affine6_alu` eliminating `149:626` LM-head spills `79.2 -> 10.6 ms` at `S=8`, SLM-dedup `qwen4_moe_gate_up_s2_alu` eliminating `243:400` spills for `S=2..8`, and fused-norm/multi-slot `qwen4_gdn_delta_alu` replacing `123:236`-spilling `SIMD32` `gdn_delta`) lifts plain `S=1` decode to **20.44 tok/s** (~94% of DDR5 UMA bandwidth), `MTP gamma=1` to **25.47 tok/s**, `S=8` verify to **176.1 ms** (`-31.0%`, `14/16` parity), `S=16` to **249.5 ms** (`-45.6%`), and live SSE PromptLookup file edits to **44.67 tok/s** (`NANOVK_NO_SIMD16=1` disables).
2. **SIMD16 Hybrid FP16-Inner / FP32-Outer ALU Prefill (`use_alu_gemm`):** Without XMX hardware, Xe-LPG's 256-bit GRFs hold 16× FP16 lanes in **1 GRF** (vs 2 GRFs for FP32 in SIMD16) and execute 16-wide `mad(16):hf` at **2x FP32 rate** (9.4 TFLOPS FP16 peak vs 4.7 TFLOPS FP32). Nine native-SIMD16 ALU shaders auto-select when `!use_cm16 && !use_xmx && use_simd16 && has_fp16` (`NANOVK_NO_ALU_GEMM=1` disables), leaving Apple, AMD, NVIDIA, and Intel Xe3 paths untouched:
   - **Zero-spill `BK=32` conflict-free `f16vec4` SLM GEMMs:** `qmm_affine8_gemm_alu` (enabled at `S >= 8`), `qwen4_hc_up_gemm_alu`, `qwen4_moe_router_gemm_alu` (`42.8 -> 8.6 ms`), `qwen4_moe_gate_up_gemm_alu`, and `qwen4_moe_down_gemm_alu` (`TILE_T=32`, enabled at `S >= 16`) store tiles in `shared f16vec4 [...][9]` (`6.75–11.4 KiB` SLM, 100% 32-bank conflict-free) with `[[dont_unroll]]` and zero-cost Intel scalar regioning `r1.<i><0>:hf`, flushing FP16 partials into FP32 accumulators every `BK=32` steps with **`0:0 spills:fills`** and pushing `S=512` prefill **5.92x** from `65.9` to **390.3 tok/s** (`1,311.9 ms`, `cos=0.965`) and live 1,440-tok server prefill to **299.4 tok/s** (`4.81 s` TTFT).
   - **FP16-SLM `Bc=16` FlashAttention & Lean SIMD16 Prefill GDN:** `qwen4_attn_flash_alu` (`4 GQA heads x Br=4`, 128-bit `uvec4` loads into `f16vec4` `Bc=16` SLM with FP16 `Q*K` dots and FP32 softmax/V-accum, BF16 & Q8_0 KV) halves `10x FullAttention` (`203.6 -> 102.2 ms`, `cos=1.000000/1.000000`). Splitting lean `qwen4_gdn_delta_p_alu` (prefill, `78.6 ms` across 30 layers) from fused-norm/multi-slot `qwen4_gdn_delta_alu` (decode/verify) keeps all 7/7 `nanovk xmx-test` checks passing at `cos >= 0.999995`.
3. **Zero-Spill Native `SIMD16` Inkling-2-Mini (`inkling2.zig`, `inkling2_mtp.zig`):** Enabling native Intel `SIMD16` (`use_simd16`) with `[[dont_unroll]]` and subgroup-size-agnostic `gl_NumSubgroups`/`gl_SubgroupSize` indexing across `qmm_affine4`, `qmm_affine4_s8`, `inkling_depth_attn`, `inkling_moe_gate_up_batched`, `inkling_moe_down_batched`, and NVFP4 `S=1` MoE (`moe_gate_up_nvfp4` / `moe_down_combine_nvfp4`, keeping MXFP8 untouched) eliminates every Xe-LPG GRF spill across all 19 trunk shaders (`inkling_depth_attn` `71:171` -> `0:0`, `5,665 -> 1,494` insts; `qmm_affine4_s8` `30:52` -> `0:0`; `moe_*_batched` `48:90` / `42:78` -> `0:0`). This lifts Inkling-2-Mini `S=4` **+38.8%** (`22.4 -> 31.1 tok/s`), `S=8` **+44.0%** (`27.5 -> 39.6 tok/s`), plain decode to **14.70 tok/s**, and Markov MTP `gamma=1` **+14.1%** (`13.45 -> 15.35 tok/s`, now faster than plain) with `16/16` `S=8`, `13/13` rewind, and **256/256 bit-exact** `GEN == MTP` parity.

---

## Performance Progression

### Qwen4-35B-A3B Decode Throughput on Apple M1 Ultra (tok/s)

![Qwen4-35B-A3B Decode Throughput on Apple M1 Ultra (Linux)](docs/images/qwen4_decode_throughput.svg)

### Qwen4-35B-A3B 512-Token Prefill Throughput on Apple M1 Ultra (tok/s)

![Qwen4-35B-A3B 512-Token Prefill Progression on Apple M1 Ultra (Linux)](docs/images/qwen4_prefill_throughput.svg)

### Live OpenAI/Ollama/SSE Server Progression on M1 Ultra (`v0.1.0` -> `v0.9.0`, `--max-ctx 98304 --kv-q8`)

| Live HTTP/SSE Workload (`:8098`) | `v0.1.0` (`32K` BF16) | `v0.3.0` (`32K` BF16) | `v0.4.0` (`96K` Q8_0) | `v0.5.0` (`96K` Q8_0) | `v0.9.0` (370 Dual-ANE + C=16 WY GDN + G13D 128-Split `coopmat`) |
|---|---:|---:|---:|---:|---:|
| Direct code / Ollama `/api/chat` (SSE/JSON) | 67.9 tok/s (`0.65 s`) | 106.73 tok/s (`0.287 s`) | 109.81 tok/s (`0.282 s`) | 109.8 tok/s | **112.1 tok/s** Ollama / **109.8** Code (`110.3` CLI MTP, `82.9` S=1) |
| Tool call (`temp=0.6`, `prompt=175`, SSE) | 71.9 tok/s (`1.64 s`) | 107.61 tok/s | **109.19 tok/s** | **109.2 tok/s** | **109.2 tok/s** (OpenAI `/v1` + Ollama `/api`) |
| Verbatim file edit (SSE, suffix lookup) | - | 118.17 tok/s | 155.38 tok/s | **171.29 tok/s** | **171.3 tok/s** (`ng=378/35`, `100%` accept) |
| Long-distance file edit (`prompt=8,329`) | - | - (missed 4K cap) | **125.96 tok/s** | **126.0 tok/s** | **126.0 tok/s** (`98.4%` accept, ~7.8K back) |
| Long-context Q8_0 decode (`17K–20.5K` ctx) | - | - | 41.96 tok/s (`18.3K`) | 55.15 tok/s (`21.1K`) | **77.81 tok/s** (`17.2K`) / **88.29 tok/s** (`20.5K`, **+85% vs v0.4.0**) |
| Ultra-long Q8_0 / BF16 decode (`40.6K` / `25.6K`) | - | - | - | 42.1–47.3 tok/s (scalar) | **64.3–73.6 tok/s** (`40.6K` Q8, **+60%**) / **76.15** (`25.6K` BF16) |
| Long-context Q8_0 prefill (`21.1K` cold) | - | - | - | 38.04 s (`554.1 tok/s`) | **30.09 s** (**701.4 tok/s**, `-7.95 s` vs `v0.5.0`, `-3.95 s` vs `v0.7.0`) |
| Interleaved `21K` switch & `40K` rewind TTFT | - | - | 38.2 s (cold re-prefill) | 366.6 ms (`13.5 ms`) | **366.6 ms** (`12.4 ms` 21K archive, **104x**) · **1,062 ms** `40K` rewind (**71.5x**) |
| Cold server ready (`96K` Q8 + Dual-ANE) | - | - | 8.68 s | 8.65 s | **7.99 s** (157 exact `>= 64 MiB` / `128 MiB` slabs) |

---

## System Architecture

```mermaid
flowchart LR
    Client["OpenAI / Ollama / OpenCode / Pi Client"] -->|"HTTP/1.1 + SSE / NDJSON"| Server["server.zig\nAll-Zig HTTP + Micro-Batching + 2-Slot KV Archive"]
    Server --> Tok["tokenizer.zig + chat_template.zig\n248K Tiktoken BPE + ChatML + XML Tools"]
    Server --> Lookup["prompt_lookup.zig + sampler.zig\nO(1) 96K Multi-Length Suffix Lookup + Exact Rejection"]
    Tok --> Engine["models/qwen4.zig & inkling2.zig\nPure-BDA Graph + Pre-Rec CBs + Ping-Pong GDN + Q8_0 Split-KV"]
    Lookup --> Engine

    Engine -->|"Apple UMA (appleFragRc=true)\nG13D 128-Split coopmat KV"| AppleGPU["Apple M1 Ultra 64-Core GPU\n+ Dual-ANE (370 H13J Handles)"]
    Engine -->|"Discrete GPU (is_discrete=true)\nPortable coopmat + Wave32"| DiscreteGPU["AMD RDNA 4 / NVIDIA RTX\nFull VRAM or Multi-Slab HotExpertCache"]
    Engine -->|"Intel Xe3 UMA (8x16x16 BF16 XMX)\nNative SIMD16 + Chunkwise WY GDN"| IntelGPU["Intel Arc B390 Xe3 (Mesa ANV)\n16 Dedicated XMX/SIMD16 Shaders"]
    Engine -->|"Zero-Copy mmap\n128 Safetensors Shards"| PLE["51B-Param Per-Layer Embeddings\n(No GPU Heap Copy)"]

    AppleGPU --- UMA[("64 GB Unified Memory\n719 GB/s")]
    DiscreteGPU --- VRAM[("8–32 GB GDDR6/6X/7 VRAM\n+ HOST_CACHED Pinned RAM")]
    IntelGPU --- Xe3UMA[("23 GB LPDDR5x UMA\n114 GB/s · Exact/128 MiB Slabs")]
```

### 1-Submit Fused MTP Verify+Draft & O(1) Multi-Length Suffix Lookup

Instead of snapshotting 60 MiB of GatedDeltaNet recurrent states every speculative round or issuing two back-to-back Vulkan submits (`verify` then `draft`) on every accepted round, `nanovk` combines a double-buffered GDN state slab (`2 x 60 MiB`) with **single-submit speculative verify+draft (`stepVerifyAndDraft()`)** and **last-token-only (`S=1`) MTP layer execution**. Outside `<think>` blocks, `PromptLookupIndex` maintains a 4-gram hash chain over the entire 96K context (`< 2 us` per step), extends matches backwards up to 32 tokens to choose the **longest suffix match**, and dynamically drafts `K=4..11` tokens verified in one `stepBatch(S=K+1)` call with exact lossless rejection sampling (`sampleExcluding()`):

```mermaid
sequenceDiagram
    participant CPU as CPU Coordinator
    participant GPU as Vulkan BDA GPU (Apple / AMD / NVIDIA / Intel)
    participant GDN as GDN Ping-Pong State (A / B)

    alt Outside reasoning & longest-suffix match found across full history (K=4..11)
        CPU->>GPU: Single Submit: Verify [anchor, d1..dK] (S=K+1) + Exact Rejection
        CPU->>GPU: 1x mtpCommitAndDraft (last-token-only MTP tail) -> next_draft
    else Default 1-Submit Fused MTP (gamma=1)
        CPU->>GPU: Single Submit: Verify [anchor, draft] (S=2) + Speculative MTP Draft
        GPU->>GDN: Read active half A -> compute t=0, t=1 -> write post-S state to alt half B
        GPU->>GPU: LM Head + Argmax/Compact + GPU prep [draft, v1] -> S=1 MTP Draft Tail (slot 4)
        GPU-->>CPU: Verified tokens [v0, v1] + pre-computed next_draft
        alt Draft accepted & sampled tok2 == v1 (~83-99% of rounds)
            CPU->>GDN: Flip 1 bit (active = B) & adopt next_draft — 0.000 ms, 0 extra submits!
        else Rejected or temp>0 diverged tok2
            CPU->>GPU: Fallback Submit: commitSpec(A -> A, keep=1) / exact MTP draft
        end
    end
```

---

## Key Cross-Platform Engineering Insights

### Universal Pure-Vulkan Architecture
1. **Zero-Descriptor Pure-BDA:** Passing 64-bit GPU pointers directly in push constants (`VK_KHR_buffer_device_address`) eliminates descriptor set management and works identically across Mesa Borealis (Apple), Mesa RADV (AMD), NVIDIA proprietary Vulkan drivers, and Mesa ANV (Intel Xe3 and Xe-LPG).
2. **GQA 8-Head Shared Split-KV FlashDecoding (`qwen4_attn_sdpa{_q8}.comp` & `qwen4_attn_sdpa{_q8}_g13d.comp`):** Phase 1 dispatches `(2, S, num_splits)` where each workgroup computes all 8 Q heads sharing 1 KV head in L1 using contiguous KV chunks, overlapped K/V/scale loads before `subgroupAdd`/`exp`, and 1-`exp` online softmax (cutting KV DRAM bandwidth up to **8x**). `sdpaNumSplits()` scales high-SM discrete GPUs across 6 pre-recorded CB buckets up to **32/64/128 splits** at `2K/8K/32K+` ctx (`512` split slots / `8.13 MiB`), lifting live RTX 5090 `112K-114K` Q8_0 decode from `37.9` to **131.5-137.4 tok/s** (**3.6x**) and `45K-51K` to **204-236 tok/s**. On Apple G13D (`has_apple_frag_rc`), `sdpaNumSplits()` also scales to **64/128 splits** at `8K/16K+` (`S=1`) and `24K+` (`S=2`), dispatching dedicated `<= 16 KiB` (2 WGs/core) **`16×16×16` GQA-8 `coopmat` Split-KV FlashDecoding** shaders (`qwen4_attn_sdpa_q8_g13d.comp` + BF16 twin `qwen4_attn_sdpa_g13d.comp`) that pack 8 Q heads × up to 2 tokens into one `16×256` tile — cutting `10× FullAttn @ 40K` (`S=2`) from `16.49` to **`6.12 ms` (2.69x)** and lifting live M1 Ultra Q8_0 decode to **77.81 tok/s** @ `17.2K`, **88.29 tok/s** @ `20.5K`, and **64.3–73.6 tok/s** @ `40.6K` (**+45.6%–60.0%**).
3. **8-Slot Rolling `PrefixCache` + 2-Slot Pinned-RAM KV Archive (`server.zig`):** Maintains 8 live checkpoints per session (`sys_end`, latest prompt/turn, and 5 rolling demoted historical turns) so agent retries and 1-turn rewinds restore directly from a recent checkpoint instead of falling back to `sys_end` (**296.2 ms** TTFT vs `28.59 s` cold re-prefill at `84.5K` ctx on RTX 5090 = **96.5x**; **1,062 ms** vs `76.0 s` cold at `40K` ctx on M1 Ultra = **71.5x**), while discrete `17..48`-token incremental remainders at `>= 16K` ctx route to GQA Split-KV `stepBatch`. On session switches, the 2-slot pinned-RAM KV Archive snapshots and restores only active `0..pos` KV rows + GDN/PLE recurrent states (**12.4 ms** for 21K tokens on M1 Ultra, **29.6 ms** for 10K tokens on RTX 3070 Ti, **4.4 ms** for 3.1K tokens on Intel Arc B390).
4. **Zero-Multiply Symmetric Q8_0 KV Cache & Exact/128 MiB Slab Packing:** Quantizing K and V per `(head, pos)` to signed `int8[-127, 127]` (`256 B/pos`) + `f32` scale (`4 B/pos`) halves KV memory (`1.05 GiB` @ `96K` ctx, `357 MiB` @ `32K` ctx) with zero per-element dequant multiplies. Exact-sizing `>= 64 MiB` UMA/host tensors + `128 MiB` pack slabs in `weights.zig` eliminates multi-gigabyte slab slack (**-3.3 GiB** on Qwen4, **-8.8 GiB** on Inkling-2-Mini) and cuts cold load times across platforms (`8.65 -> 7.99 s` M1 Ultra server, `7.67 -> 5.60 s` RTX 3070 Ti CLI).

### Discrete GPU Engine (AMD RDNA 4 & NVIDIA RTX)
5. **Vulkan 1.3 `subgroupSizeControl` (Wave32 & Xe3 SIMD16):** RADV GFX1200 defaults to Wave64 (`subgroupSize = 64`), and Intel ANV Xe3 uses variable `min=16..max=32`. `vk_ctx.zig` chains `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo{ .requiredSubgroupSize = 32 }` whenever native `subgroupSize != 32` or `min != 32 || max != 32` (restoring Wave32 + `1,641.5 tok/s` WMMA on AMD RDNA 4), and exposes `createPipelineSubgroup16()` for native Intel Xe3 SIMD16 kernels, with zero overhead on Apple/NVIDIA.
6. **Multi-Slab 64-Bit BDA `HotExpertCache`:** Stores direct 64-bit BDA slot pointers (`U64BufRO`) across up to 8 VRAM slabs (`<= 3.38 GiB/slab`, bypassing RADV's 4 GiB `maxBufferSize`), dynamically promoting hottest routed experts from pinned host RAM via batched `vkCmdCopyBuffer` with 2x hysteresis + bounded aging (`97.5–99.5%` VRAM hit rate on 16 GB cards; 1,265–1,452 hot slots on 8 GB cards).
7. **VRAM Budget-Aware Placement & Portable `coopmat` Prefill:** Keeps all non-MoE core weights, scratch, KV, and GDN states in `DEVICE_LOCAL` VRAM, automatically enables full-VRAM mode (`!keep_trunk_moe_in_ram` + VRAM `logits_bf16` + background mmap PLE warmup) on `>= 20 GiB` free-VRAM GPUs, pins Qwen4's 432 MiB MTP routed MoE in VRAM on `>= 6 GiB` free-VRAM GPUs, uses `HOST_CACHED` GTT + `barrierTransferToCompute()` + `amdgpu` TTM stale-budget retry, and routes non-Apple 16×16 `coopmat` GPUs to portable `TILE_T=16` / `BM=128` `*_p.comp` shaders (**7,811.0 tok/s** RTX 5090, **1,641.5 tok/s** RX 9060 XT, **789.1 tok/s** RTX 3070 Ti).
8. **Blackwell `coopmat` Safety, 64B-Aligned Pre-Recorded CBs & Continuous Micro-Batching:** Replaced a non-atomic shared flag and conditional workgroup `barrier()` in `qwen4_attn_flash_p.comp` (`RESCALE_O`) with subgroup-uniform `subgroupOr()` + subgroup-only `memoryBarrierShared(); subgroupBarrier();`, resolving Blackwell (`RTX 5090` SM 120) `Xid 109` faults with full `spirv-val --target-env vulkan1.3` validation. Discrete decode uses dedicated GDDR7-tuned `*_d.comp` shaders (zero-smem 260-WG split-K=8 HC, 4-stream HC up prefetch, software-pipelined `qmm_affine8_d`, warp-parallel `S=2..8` MoE dedup + 2-step prefetch, fused `rmsnorm_gated` in `gdn_delta` gated on `is_discrete`), plus **64-byte-aligned pre-recorded ping/pong Vulkan command buffers** (`step_cbs[2][2][4]` and `multi_cbs[8][4]`, reading dynamic `pos`/`kv_off` from `+0/+64/+128` BDA control slots) eliminating ~1.1–1.4 ms/step of CPU recording overhead (**361.9 tok/s** MTP `gamma=1`, **233.1 tok/s** plain `S=1`, **348.4 tok/s** solo Ollama JSON on RTX 5090; **78.7 tok/s** MTP on RX 9060 XT). For prefill, `qmm_affine8_gemm_p.comp` uses an 8-subgroup `BM=64, BN=64, BK=64` padded tile alongside full-VRAM 1,024-WG `qwen4_gdn_delta_p.comp` (**7,811.0 tok/s** RTX 5090). For concurrent serving, `--max-batch-slots <1..8>` runs a `poll()`-driven continuous micro-batching scheduler (`runBatchedLoop()` + `stepBatchMulti()`) with disjoint per-slot VRAM slabs and immediate `scrubSlot()` + `ZeroingAllocator` wipe (**476–783 agg tok/s** live `B=8` HTTP on RTX 5090; **80.7 agg tok/s** GPU `B=8` on Intel Arc B390).

### Apple Silicon / AGX Engine (`appleFragRc=true`)
9. **Hardware-Exact AGX Hot-Path Preservation, Dual-ANE 370-Handle Split, `C=16` WY GDN & G13D 128-Split `coopmat` FlashDecoding:** Detects Apple G13D on both PCI vendor ID `0x106B` and Mesa `0x10005` (`"Apple"`), routing Apple Silicon to dedicated zero-spill UMA shaders: `frag_rc` direct-register coopmat, 128-bit `uvec4` loads in MoE GEMMs and `qwen4_attn_flash_q8` (`10x AttnFlash(4K)` `96.94 ms`), `<= 16 KiB` 2-WG/core `C=16` Chunkwise WY GatedDeltaNet (`qwen4_gdn_wy_prep_g13d.comp` + `qwen4_gdn_chunk_g13d.comp`, cutting `30x` GDN prefill `-24.4%` to `26.4 ms`), symmetric Dual-ANE column-split `attn_q` + `attn_output_gate` overlapped with FlashAttention plus 50/50 GPU + Dual-ANE `o_proj` with NEON fused `sigmoid(gate)` packing (370 H13J handles total), `uma_cutoff=24` coopmat routing for `25..64`-tok remainders (`-14%` latency at `17.7K`), even-`S` pair-batched shared expert, **`<= 16 KiB` 128-split `16×16×16` GQA-8 `coopmat` FlashDecoding** (`qwen4_attn_sdpa_q8_g13d.comp` + BF16 twin `qwen4_attn_sdpa_g13d.comp`, `2.69x` faster 40K `S=2` attention), and `HOST_CACHED` UMA scratch/logit reads — achieving **82.9 tok/s** plain `S=1`, **110.3 tok/s** BF16 / **106.4 tok/s** Q8 MTP (**512/512 exact**), **112.1 tok/s** Ollama JSON, **171.3 tok/s** SSE edit, **77.81 tok/s** (`17.2K`) / **88.29 tok/s** (`20.5K`) / **64.3–73.6 tok/s** (`40.6K`) Q8_0 long-ctx decode (**76.15 tok/s** @ `25.6K` BF16), **1,062 ms** `40K` 1-turn rewind (**71.5x**), **701.4 tok/s** live `21.1K` cold prefill (`30.09 s`), and **1,088–1,092 tok/s** Dual-ANE `S=512` prefill.

### Intel Xe3 / Mesa ANV Engine (`8x16x16` BF16 XMX + Native `SIMD16`)
10. **Dedicated Xe3 XMX Prefill & Native `SIMD16` Decode:** When `!has_coop_mat_16x16 && has_coop_mat_8x16 && has_coop_mat_bf16`, `nanovk` auto-selects **16 dedicated Xe3 shaders** (`*_xmx.comp` & `*_xmx16.comp`): native `8x16x16` BF16 XMX prefill with `uvec4` ColumnMajor zero-transpose loads, `< 24 KiB` SLM packing, `TILE_T=32` MoE grouping (used for both `S=512` prefill and `S >= 8` verify/multi-batch), chunkwise WY XMX GatedDeltaNet (`C=32`, **2.9x faster** than sequential), GQA-4 shared `Br=16` FlashAttention XMX (`-29%`), overlapped 512-token NVMe PLE prefetch, and spill-free native `SIMD16` decode (`qmm_affine8*`, `*_xmx16` HC/MoE) — hitting **1,021.5 tok/s** `S=512` prefill, **44.1 tok/s** MTP `gamma=2`, **48.6 tok/s** live Ollama JSON, **80.7 agg tok/s** `B=8`, and **92%** of physical LPDDR5x UMA bandwidth (`29.7 ms` `B=1` step).

---

## Detailed Kernel Breakdown (Apple M1 Ultra, `qwen4-batch-test`, Q8_0 KV)

| Component | `S=1` Decode | `S=2` MTP Verify | `S=3` MTP Verify | `S=8` Batched | Key Shaders & Optimization |
|---|---:|---:|---:|---:|---|
| `81x` Hyper-Connections | 3.38 ms | **3.56 ms** | **4.96 ms** | **7.55 ms** | `qwen4_hc_norm_down` (`S=1,2`), 33-WG `qwen4_hc_norm_down_s2` (`S>=4` even), `qwen4_hc_up_s2`/`s3` |
| `30x` GatedDeltaNet | 3.37 ms | **4.26 ms** | **5.52 ms** | 13.38 ms | `qmm_affine8_s2`/`s3`, `qwen4_gdn_conv`, 32-lane `qwen4_gdn_delta`, zero-barrier `uvec2` `qwen4_rmsnorm_gated` |
| `10x` FullAttention | 1.10 / 1.67 ms | **1.33 / 1.61 ms** | **1.62 / 1.67 ms** | 3.56 / 3.64 ms | BF16 / Q8_0 (`qwen4_attn_qk_rope_q8`, `qwen4_attn_sdpa{_q8}_g13d` 128-split `coopmat`: `40K S=1/S=2 = 5.98 / 6.12 ms`) |
| `40x` MoE + Shared Expert | 3.78 ms | **5.48 ms** | **7.14 ms** | 16.57 ms | `qwen4_moe_router`, `qwen4_sh_gate_up_s2`/`s3`, `qwen4_moe_down_fused` (UMA) / `*_d` (discrete `HotExpertCache`) |
| `1x` 6-bit LM Head (`248,320 x 2048`) | **1.18 ms** | **1.66 ms** | **2.15 ms** | 4.18 ms | Pure `S=1` 6 KB `qmm_affine6_s12`; dedicated low-register `qmm_affine6_s2` & `qmm_affine6_s3` |
| `1x` Argmax | 0.29 ms | 0.29 ms | 0.29 ms | 0.27 ms | 2-stage 64-WG `uvec4` `qwen4_argmax_fast` (~0.04 ms in-batch) |
| **Full 40-Layer Total (incl. commit)** | **12.02–12.81 ms** | **15.73 ms** (`7.86 ms/tok`) | **21.00–21.29 ms** (`7.00 ms/tok`) | **47.43 ms** (`5.93 ms/tok`) | **`S=16`: `83.31 ms` (`5.21 ms/tok`)** |

---

## Supported Models & Features

- **Qwen4-35B-A3B (`qwen4-35b-a3b-oq4e-mtp`):**
  - 40 layers: 30x GatedDeltaNet + 10x FullAttention, 256 routed experts (top-8, affine4 `g=64`), shared expert (affine8 `g=128`), 81x Hyper-Connections (affine8 `g=64`), 6-bit affine `lm_head [248320, 2048]`, Layer-1 51B-parameter Per-Layer Embeddings (zero-copy `mmap`).
  - Symmetric **Q8_0 KV cache** (`--kv-q8` / `NANOVK_KV_Q8=1`, default on discrete GPUs and `<= 24 GiB` UMA heaps) + **GQA 8-Head Shared Split-KV FlashDecoding** (`32K–96K+` context).
  - Built-in 1-layer FullAttention+MoE MTP speculative decoding (`gamma=1` 1-submit fused, `gamma=2`, and O(1) full-context multi-length suffix prompt-lookup `K=4..11`, with greedy & exact Leviathan/Chen rejection sampling).
  - Optional DFlash2 parallel block-8 drafter (`qwen4_dflash2.zig`) and optional Apple Asymmetric Dual-ANE prefill offload (`--anec-dir`, 370 H13J handles).
- **Inkling-2-Mini (`inkling-2-mini-mlx-4bit`):**
  - 24 physical layers (3x looped 12-layer core = 48 visits/token), 128 routed experts top-8 (NVFP4 layers 0–22 + MXFP8 layer 23), sliding + full relative attention with sinks, depth attention residuals, message gates, static + dynamic short convolutions, 8-token Markov MTP head, and full discrete-GPU multi-slab NVFP4 `HotExpertCache`.
- **Native OpenAI & Ollama Server (`nanovk serve`):**
  - OpenAI endpoints: `GET /health`, `GET /v1/models` (`--model-name` + `--model-alias` + `default_model` + model path), `POST /v1/chat/completions`, `POST /chat/completions`, `POST /v1/completions`.
  - Native Ollama endpoints: `GET /`, `GET /api/version`, `GET /api/tags` (with real SHA-256 `digest`), `GET /api/ps` (`size_vram`), `POST /api/chat` (`format: "json"`, `think`, `options.*`, `tools`, NDJSON streaming & single JSON response), and `POST /api/generate` (`raw`, `system`, `keep_alive: 0` immediate session unload + scrub).
  - Full OpenCode & Pi protocol support: `reasoning_content` (`enable_thinking` / `reasoning_effort` including OpenAI `none`/`minimal`/`medium`/`high`/`xhigh` aliases / `preserve_thinking`), schema-coerced XML `tool_calls`, `stream_options.include_usage`, `: keepalive` SSE heartbeats during prefill, chunked transfer encoding up to 16 MiB, monotonic Prefix KV/GDN cache, and **2-slot Pinned-RAM KV Archive**.
  - Continuous Micro-Batching (`--max-batch-slots <1..8>`): `poll()`-driven scheduler in `server.zig` accepting concurrent OpenAI and Ollama streaming/non-streaming requests between GPU decode ticks, prefilling into isolated VRAM slots via `prefillSlotFull()`, stepping all active requests in one pre-recorded `stepBatchMulti()` submit, and immediately scrubbing each slot's VRAM + `ZeroingAllocator` RAM on completion or mid-stream disconnect.
  - Security & Multi-GPU Hardening: binds `127.0.0.1` by default (strict `inet_pton` fail-closed), disables CORS unless `--cors-origin <origin>` is passed, enforces socket `SO_RCVTIMEO`/`SO_SNDTIMEO` (`--io-timeout <sec>`, default `30`), supports fail-closed PCI bus GPU selection (`--gpu 0000:02:00.0` via `VK_EXT_pci_bus_info`), uses freeing `std.heap.c_allocator` wrapped in `ZeroingAllocator` (`std.crypto.secureZero` on `free`/`resize`/`remap`) so server RSS stays flat and request buffers are zeroed on release, and offers `--no-prefix-cache` stateless zero-retention mode (disables PrefixCache + KV archive, omits `prompt_tokens_details.cached_tokens`, and runs `scrubSessionMemory()` after every request to zero active KV rows, MTP KV, both GDN ping-pong halves, conv states, GPU scratch, host scratch, and `PromptLookupIndex`).

---

## Repository Structure

```text
.
├── build.zig                    # Zig 0.16 build + automatic glslc SPIR-V compilation & embedding
├── build.zig.zon                # v0.9.0
├── LICENSE                      # MIT
├── docs/images/                 # Cross-platform & progression SVG benchmark charts
├── scripts/
│   ├── compile_qwen4_ane_se.py      # Compile 40x Shared Expert H13 .anec kernels
│   ├── compile_qwen4_ane_gdn_z.py   # Compile 30x GDN in_proj_z H13 .anec kernels
│   └── compile_qwen4_ane_m7.py      # Compile sibling gdn_out / gdn_qkv / attn_q ANE banks
├── src/
│   ├── main.zig                 # CLI dispatcher (serve, qwen4-*, inkling-*, xmx-test, ane-*, tok-test, membw)
│   ├── server.zig               # Pure-Zig POSIX HTTP/1.1 OpenAI + Ollama server + micro-batching + ZeroingAllocator + KV Archive
│   ├── inkling_server.zig       # Native Inkling-2-Mini OpenAI + Ollama server + 6-slot PrefixCache + 2-slot KV Archive
│   ├── prompt_lookup.zig        # O(1) hash-chained multi-length suffix prompt-lookup index (96K+ ctx)
│   ├── tokenizer.zig            # Native Qwen4 248K Tiktoken BPE + HuggingFace ByteLevel BPE + streaming UTF-8 decoder
│   ├── unicode_tables.zig       # Compact Unicode category tables for BPE pre-tokenization
│   ├── chat_template.zig        # Exact Qwen4 ChatML encoder + thinking/XML tool-call stream parser
│   ├── inkling_chat_template.zig # Exact Inkling-2 chat template + thinking/JSON tool-call stream parser
│   ├── sampler.zig              # Single-pass BF16 top-K/top-P/min-P + exact MTP & suffix rejection sampling
│   ├── safetensors.zig          # Zero-copy mmap safetensors reader + page release
│   ├── weights.zig              # Hybrid discrete-VRAM + pinned-RAM / exact >=64 MiB + 128 MiB UMA slab allocator
│   ├── backend/
│   │   ├── vk_ctx.zig           # Vulkan 1.3 BDA + 16x16/8x16 BF16 coopmat + Wave32/SIMD16 subgroupSizeControl + PCI bus selection
│   │   ├── ane_ctx.zig          # Dynamic libane.so Dual-ANE wrapper + hardware telemetry
│   │   └── shaders/             # 121 GLSL 460 compute shader sources + common_bda.glsl
│   └── models/
│       ├── qwen4.zig            # Qwen4-35B-A3B trunk + MTP + Q8_0 Split-KV + HotExpertCache + Xe3 XMX + Dual-ANE
│       ├── qwen4_ane.zig        # Dual-ANE 6-bank (370-handle) loader & persistent Session
│       ├── qwen4_dflash2.zig    # DFlash2 parallel block-8 drafter
│       ├── inkling2.zig         # Inkling-2-Mini trunk + multi-slab NVFP4 HotExpertCache
│       └── inkling2_mtp.zig     # Inkling-2-Mini 8-token Markov MTP drafter
└── tests/
    ├── parity_mlx.py            # Kernel-level parity gate vs MLX
    ├── verify_qwen4_mlx.py      # End-to-end Qwen4 parity vs MLX
    └── verify_inkling2_mlx.py   # End-to-end Inkling-2-Mini parity vs MLX
```

---

## Prerequisites & Build

### Requirements
- **Hardware (any of):**
  - **Apple Silicon** (M1/M2 family on `linux-asahi` + Mesa/Asahi Borealis Vulkan ICD; optional `libane.so` Dual-ANE)
  - **AMD RDNA 3/4** (tested on Radeon RX 9060 XT 16 GB with Mesa RADV 26.2+, Vulkan 1.3 `subgroupSizeControl` + `VK_KHR_cooperative_matrix`)
  - **NVIDIA RTX** (tested on GeForce RTX 5090 32 GB Blackwell and RTX 3070 Ti 8 GB Ampere with NVIDIA Vulkan 1.3 driver + `VK_KHR_cooperative_matrix`)
  - **Intel Arc Xe3** (tested on Arc B390 Panther Lake iGPU with Mesa ANV 26.2+, Vulkan 1.3 `subgroupSizeControl` + `VK_KHR_cooperative_matrix` `8x16x16` + `VK_KHR_shader_bfloat16`)
  - **Intel Arc Xe-LPG** (tested on Core Ultra 7 165H Meteor Lake with Mesa ANV, SIMD16 and FP16 arithmetic)
- **Toolchain:**
  - `zig` `0.16.0`
  - `glslc` (`shaderc`) with Vulkan 1.3 + SPIR-V 1.6 support

### Build & Test

```bash
zig build test -Doptimize=ReleaseFast
zig build -Doptimize=ReleaseFast
```

The **121 GLSL sources** are compiled into **126 compute shader variants** by `build.zig` via `glslc --target-env=vulkan1.3 -O` and embedded directly into `./zig-out/bin/nanovk`.

---

## Quick Start

### Discrete GPU (NVIDIA RTX 5090 32 GB / AMD RX 9060 XT 16 GB / NVIDIA RTX 3070 Ti 8 GB)

No special driver env vars needed: `nanovk` automatically detects `discreteGpu`, selects full-VRAM mode on `>= 20 GiB` free VRAM (or multi-slab `HotExpertCache` via `VK_EXT_memory_budget` on 8-16 GB cards), enables `Q8_0` KV cache, and enforces Wave32 on AMD RDNA:

```bash
# Example: 32K ctx on 8 GB VRAM (or --max-ctx 65536 on 16-32 GB VRAM)
./zig-out/bin/nanovk serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --host 127.0.0.1 \
  --port 8098 \
  --max-ctx 32768 \
  --kv-q8 \
  --temp 0.6 \
  --max-tokens 8192

# Example: Multi-GPU PCI pinning + stateless zero-retention + continuous micro-batching (OpenAI + Ollama API)
./zig-out/bin/nanovk serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --gpu 0000:02:00.0 \
  --host 127.0.0.1 \
  --port 11434 \
  --max-ctx 32768 \
  --kv-q8 \
  --max-batch-slots 8 \
  --no-prefix-cache \
  --io-timeout 30 \
  --model-name qwen4-35b-a3b
```

### Intel Arc Xe3 Integrated GPU (`Mesa ANV`, Linux UMA Laptop)

`nanovk` automatically detects `8x16x16` BF16 XMX + native `SIMD16`, defaults to `Q8_0` KV cache on `<= 24 GiB` UMA heaps, uses exact-sized `>= 64 MiB` + `128 MiB` slabs, and skips 12 GiB background PLE prefaulting to avoid swap thrashing. On 30–32 GiB Linux laptops, pass `ttm.pages_limit=6291456` (24 GiB) on the kernel command line to unlock the full ANV `DEVICE_LOCAL` heap:

```bash
./zig-out/bin/nanovk serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --host 127.0.0.1 \
  --port 8098 \
  --max-ctx 32768 \
  --kv-q8 \
  --temp 0.6 \
  --max-tokens 8192
```

### Apple Silicon (`linux-asahi` + Mesa Borealis + Dual-ANE)

```bash
export VK_DRIVER_FILES=/path/to/mesa-borealis-icd/install/share/vulkan/icd.d/asahi_icd.aarch64.json
export AGX_HOIST_ADDR=1
export AGX_SMART_WAITS=1
export ANE_LIBANE=/path/to/libane.so

./zig-out/bin/nanovk serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --host 127.0.0.1 \
  --port 8098 \
  --max-ctx 98304 \
  --kv-q8 \
  --temp 0.6 \
  --max-tokens 8192 \
  --anec-dir /path/to/se_prefill_s256
```

### Test Live Streaming (OpenAI & Ollama APIs)

```bash
curl -s http://127.0.0.1:8098/health
curl -s http://127.0.0.1:8098/v1/models
curl -s http://127.0.0.1:8098/api/tags
curl -sN http://127.0.0.1:8098/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a fast binary search in Zig."}],
    "max_tokens": 512,
    "temperature": 0.6,
    "stream": true
  }'

curl -s http://127.0.0.1:8098/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Return {\"ok\": true} as JSON."}],
    "format": "json",
    "think": false,
    "stream": false
  }'
```

### Benchmarks & Verification Commands

```bash
# Hardware, Wave32/SIMD16, coopmat/XMX & memory bandwidth check
./zig-out/bin/nanovk info
./zig-out/bin/nanovk membw 512 20
./zig-out/bin/nanovk xmx-test   # Intel Xe3 7/7 XMX + Apple G13D Split-KV coopmat parity & 40K microbench

# Qwen4 batched parity (16/16 S=8, 13/13 commitSpec) & per-component timings
./zig-out/bin/nanovk qwen4-batch-test /path/to/qwen4-35b-a3b-oq4e-mtp

# Qwen4 512-token GPU-only (or Dual-ANE) prefill benchmark
./zig-out/bin/nanovk qwen4-prefill-bench /path/to/qwen4-35b-a3b-oq4e-mtp

# Qwen4 multi-slot continuous batching GPU benchmark (B=1,2,4,8 parity + throughput)
./zig-out/bin/nanovk qwen4-multibatch-bench /path/to/qwen4-35b-a3b-oq4e-mtp 8 128

# Qwen4 plain vs built-in MTP benchmarks (add NANOVK_WAIT_PLE=1 to pre-fault mmap PLE)
./zig-out/bin/nanovk qwen4-gen /path/to/qwen4-35b-a3b-oq4e-mtp "<token_ids_csv>" 256
./zig-out/bin/nanovk qwen4-mtp /path/to/qwen4-35b-a3b-oq4e-mtp "<token_ids_csv>" 256 0

# Inkling-2-Mini plain vs 8-token Markov MTP
./zig-out/bin/nanovk inkling-gen /path/to/inkling-2-mini-mlx-4bit "<token_ids_csv>" 256
./zig-out/bin/nanovk inkling-mtp /path/to/inkling-2-mini-mlx-4bit "<token_ids_csv>" 256 4
```

---

## Milestone History

| Milestone | Commit | Highlights |
|---|---|---|
| **M0** | `81e1b4a` | Zig 0.16 + Borealis Vulkan BDA skeleton, 719.1 GB/s sustained UMA membw, bit-exact MLX kernel parity |
| **M1a / M1b** | `bc5dca4`, `1cd8486` | Inkling-2-Mini end-to-end (40.79 tok/s plain, 64/64 exact MLX) + 8-token Markov MTP + batched NVFP4 MoE |
| **M2** | `0ea1feb` | Qwen4-35B-A3B pure-BDA engine, zero-copy mmap PLE, fused multi-token GDN, built-in MTP (69.23 tok/s) |
| **M3a–c** | `0849353`..`1932325` | Dual-ANE `libane.so` wrapper, concurrent GPU flood validation, Dual-ANE SE prefill + tiled GEMMs (510.1 tok/s) |
| **M4** | `1786dc6` | Qwen4 DFlash2 parallel block-8 drafter with adaptive `p_min` truncation (512/512 parity, 68.49 tok/s) |
| **M5** | `6a67f64` | Decode super-fusion (77.70 tok/s MTP) + hardware `VK_KHR_cooperative_matrix` + Dual-ANE SE+GDN-Z (740.8 tok/s) |
| **M6** | `3ff0ac7` | All-Zig OpenAI/SSE server (`nanovk serve`), `frag_rc` Q4 `BK=64` MoE, 83.66 tok/s MTP & 834.7 tok/s prefill |
| **M7 (`v0.1.0`)** | `b7badac` | **104.17 tok/s** MTP (**79.60 tok/s** plain `S=1`), O(1) ping-pong GDN commit, 128-bit kernels, FlashAttn-2 & indirect MoE (**862.0 tok/s** prefill) |
| **`v0.1.1`** | `d192ccd` | Renamed to `nanovk`; GPU candidate compaction (`qwen4_cand_compact.comp`), lazy `resetCache()`, batched SSE -> **102.95 tok/s** live `temp=0.6` SSE (`0.325 s` TTFT) |
| **M8 (`v0.2.0`)** | `1dc2d6f` | 1-submit fused MTP verify+draft (**112.91 tok/s** CLI, **108.8–112.4 tok/s** SSE), lean `S=3`, single-submit MTP chunk catchup, **898.7 tok/s** Dual-ANE prefill |
| **M9 (`v0.3.0`)** | `f178941` | **1,004.2 tok/s** Asymmetric Dual-ANE prefill (320 handles, double-buffered Q4 MoE + zero-spill FlashAttn-2), **860.7 eff. tok/s** live 4K HTTP, **118.2 tok/s** live hybrid 6-gram + MTP SSE |
| **M10 (`v0.4.0`)** | `1462835` | **96K Q8_0 KV cache** (`1.05 GiB`, 512/512 exact), **O(1) multi-length suffix lookup** (`K=4..11`, **155.4 tok/s** file edits, **126.0 tok/s** at 8.3K ctx), 33-WG `S>=4` HC (`S=8: 47.43 ms`), upgraded DFlash2 (**87.75 tok/s**) |
| **M11 (`v0.5.0`)** | `18d922e` | **Multi-Vendor Unified Pure-Vulkan Engine (Apple + AMD + NVIDIA):** hybrid discrete VRAM/PCIe allocator + multi-slab 64-bit BDA `HotExpertCache` (Qwen4 & Inkling-2-Mini NVFP4), AMD RDNA 4 Wave32 `subgroupSizeControl` (**1,641.5 tok/s** `S=512` WMMA prefill, **124.9 tok/s** SSE edit, **98.4 tok/s** SSE codegen, **42.1 tok/s** Inkling-2-Mini MTP on RX 9060 XT 16 GB), portable Tensor Core `coopmat` (**730.1 tok/s** prefill, **51.8 tok/s** MTP on RTX 3070 Ti 8 GB), GQA 8-Head Shared Split-KV SDPA (**+31.4%** 21K decode & **171.3 tok/s** SSE edit on M1 Ultra), 2-slot pinned-RAM KV archive (**13.5 ms** 21K / **29.6 ms** 10K restore), and OpenAI `reasoning_effort` aliases |
| **M12 (`v0.6.0`)** | `c0cefd7` | **Blackwell RTX 5090 + Apple M1 Ultra UMA Round 2 + Pre-Recorded CBs + Continuous Micro-Batching + Native Ollama API (4 GPUs Unified):** fixed Blackwell SM 120 `Xid 109` fault in `qwen4_attn_flash_p.comp`, auto full-VRAM mode + VRAM `logits_bf16` + background PLE warmup, zero-smem 260-WG split-K=8 HC shaders (`*_d.comp`), warp-parallel `S=2..8` MoE dedup + 2-step prefetch, discrete fused `rmsnorm_gated` in `gdn_delta` (-30 dispatches/-30 barriers), 64B-aligned pre-recorded ping/pong Vulkan command buffers (`step_cbs` & `multi_cbs`), Blackwell `BK=64` 8-subgroup `qmm_affine8_gemm_p` + 1,024-WG `qwen4_gdn_delta_p` (**7,811.0 tok/s** prefill, **361.9 tok/s** MTP, **233.1 tok/s** plain `S=1`, **348.4 tok/s** Ollama JSON, **476–783 agg tok/s** live `B=8` HTTP, **1,722.4 GB/s** membw on RTX 5090; **787.5 tok/s** prefill on RTX 3070 Ti; **1,616–1,641.5 tok/s** prefill, **78.7 tok/s** MTP & **129.4 tok/s** live file-edit on RX 9060 XT), Apple G13D contiguous 64-split KV + 1-exp softmax + ≤16 KiB zero-transpose FlashAttn-2 (`+30.9%` @ 4K) + even-S shared expert + 50/50 Dual-ANE `attn_q` (**63.5 / 68.6 tok/s** 21K decode, **1,013.7 tok/s** Dual-ANE prefill, **110.3 tok/s** CLI MTP, **82.9 tok/s** plain `S=1`, 512/512 exact on M1 Ultra), native Ollama API (`/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`), PCI bus GPU selection (`--gpu`), continuous micro-batching (`--max-batch-slots <1..8>`), and stateless zero-retention hardening (`--no-prefix-cache`, `ZeroingAllocator`, `scrubSessionMemory()`) |
| **M13 (`v0.7.0`)** | `5781520` | **All 4 GPU Vendors Unified — Intel Arc Xe3 (Panther Lake / Mesa ANV) + Cross-Vendor UMA/Slab Refinements (107 Shaders, 5 GPUs):** added 16 dedicated Intel Xe3 `8x16x16` BF16 XMX prefill & native `SIMD16` decode shaders (`*_xmx.comp` / `*_xmx16.comp`), chunkwise WY XMX GatedDeltaNet (`C=32`, 2.9x faster), `TILE_T=32` MoE grouping for `S=512` & `S>=8` verify/multi-batch, GQA-4 shared `Br=16` FlashAttention XMX (`-29%`), overlapped 512-tok NVMe PLE prefetch, variable `subgroupSizeControl` (`createPipelineSubgroup16()`), `nanovk xmx-test` (**1,021.5 tok/s** `S=512` prefill, **44.1 tok/s** MTP `gamma=2`, **48.6 tok/s** Ollama JSON, **33.6 → 80.7 agg tok/s** `B=1..8` = ~92% LPDDR5x roofline on Intel Arc B390), plus exact-sized `>= 64 MiB` + `128 MiB` UMA/host slabs and `HOST_CACHED` UMA preference benefiting all platforms (**7.99 s** cold server load, **106.4 tok/s** Q8 MTP & **112.1 tok/s** live Ollama `/api/chat` on M1 Ultra; **789.1 tok/s** prefill, **52.8 tok/s** MTP, **59.4 tok/s** Ollama JSON & **5.60 s** CLI load on RTX 3070 Ti) |
| **M14 (`v0.8.0`)** | `f8ad9f9` | **Long-Context 128-Split Discrete SDPA + 8-Slot Rolling PrefixCache + Apple M1 Ultra Dual-ANE 370-Handle Split & `C=16` WY GDN (109 Shaders):** (1) Discrete long-context (`32K-128K`) overhaul: expanded `qwen4_attn_sdpa{_q8}.comp` `s_m`/`s_l` to 128 splits and overlapped K/V/scale loads before `subgroupAdd`/`exp`, expanded `attn_split` to 512 slots (`8.13 MiB`) and `step_cbs`/`multi_cbs` to 6 buckets scaling discrete GPUs to `32/64/128` splits at `2K/8K/32K+`, expanded `PrefixCache` from 3 to 8 live rolling checkpoints (`sys_end` + latest turn + 5 historical turns), and routed discrete `17..48`-tok incremental remainders at `>= 16K` ctx to GQA Split-KV `stepBatch` (**131.5-137.4 tok/s** at `112K-114K` ctx = **3.6x**, **204-253 tok/s** at `37K-51K`, **151-166 tok/s** at `84K`, and **296.2 ms** `84.5K` 1-turn rewind TTFT = **96.5x** on RTX 5090 32 GB); (2) Apple M1 Ultra Dual-ANE & G13D prefill overhaul: column-split `attn_q` + `attn_output_gate` run symmetrically across both level-5 ANEs and overlapped with FlashAttention, 50/50 GPU + Dual-ANE `o_proj` with NEON fused `sigmoid(gate)` packing (370 handles), 128-bit `uvec4` loads in MoE GEMMs & `qwen4_attn_flash_q8` (`-13%`), `<= 16 KiB` `C=16` Chunkwise WY GDN (`qwen4_gdn_wy_prep_g13d.comp` + `qwen4_gdn_chunk_g13d.comp`, `-24.4%` GDN), and `uma_cutoff=24` (**1,088-1,092 tok/s** `S=512` Dual-ANE prefill, **701.4 tok/s** / `30.09 s` live `21.1K` cold prefill = `+13.3%` vs `v0.7.0`, and `370 ms` 44-tok prefill at `17.7K` = `+14%`) |
| **M15** | `295f4ac` | **Native Inkling-2-Mini OpenAI/Ollama Server + Hybrid Discrete Optimization (Rounds 1 & 2):** added HuggingFace ByteLevel `tokenizer.json` streaming loader + o200k Unicode pretokenizer (`Lu|Lt`/`Ll` tables), exact Inkling-2 chat template + streaming thinking/JSON tool-call parser (`src/inkling_chat_template.zig`), auto-dispatched native OpenAI `/v1` + Ollama `/api` server (`src/inkling_server.zig`), dual-pool `InklingHotExpertCache` (88% `L00..L19` NVFP4 + 12% `L20..L22` MXFP8), vectorized & CSR expert-persistent `S=256` L1-cached batched NVFP4/MXFP8 MoE (`SLIDING_RING=1280`, max `gy=128`), adaptive Markov MTP gamma (`1..5`), GPU top-K candidate compaction in `inkling_argmax_softcap.comp` (8 KiB vs 3.2 MiB PCIe), and a 6-slot rolling live `InklingPrefixCache` + 2-slot pinned-RAM `KvArchive` (`32 KiB/tok` for the 8 full-attention visits; **105.3 tok/s** cold `3.1K` prefill, **20.1-21.2 tok/s** live hybrid decode, **8.6-13.2 ms** save / **18.0-18.6 ms** restore, **535 ms** `2.46K` agent CLI TTFT = **48.1x** on RTX 5090 8.2 GiB hybrid VRAM + PCIe x8) |
| **M16 (`v0.9.0`)** | `184fe5a` | **Apple G13D `16×16×16` GQA-8 128-Split `coopmat` FlashDecoding (111 Shaders):** scaled Apple G13D `sdpaNumSplits()` to `64/128` splits at `8K/16K+` (`S=1`) and `24K+` (`S=2`) and added dedicated `<= 16 KiB` (`16,320 B`, 2 WGs/core) `simd_matrix_fmadd32` Split-KV shaders `qwen4_attn_sdpa_q8_g13d.comp` & BF16 twin `qwen4_attn_sdpa_g13d.comp` (strictly gated on `has_apple_frag_rc` with zero discrete/Xe3 diff, multi-slot-safe `dispatchAttnSdpaMulti`, and `nanovk xmx-test` parity + 40K microbench): **`10× FullAttn @ 40K` (`S=2` Q8_0) `16.49 → 6.12 ms` (`2.69x`)** and `S=1` `9.19 → 5.98 ms` (`1.54x`), lifting live Apple M1 Ultra `:8098` decode to **77.81 tok/s** @ `17.2K` (`+20.2%`), **88.29 tok/s** @ `20.5K` (3/3 needle recall), **64.3–73.6 tok/s** @ `40.6K` Q8_0 (**`+45.6%–60.0%`**), **76.15 tok/s** @ `25.6K` BF16 (3/3 recall), and **1,062 ms** `40K` 1-turn rewind (**71.5x**), with `cos=1.000000` isolated parity and `64/64` CLI bit-exactness |

---

## License

MIT — see [LICENSE](LICENSE).
