# Performance and verification

[README](../README.md) · [Run the benchmarks](#run-the-benchmarks) · [Serving guide](serving.md) · [Architecture](architecture.md)

| Platform | Measurements |
|---|---|
| [Intel Meteor Lake](#intel-meteor-lake) | v0.10.0 prefill, decode, verification, continuous batching and expert tiles |
| [Cross-platform summary](#cross-platform-summary) | v0.9.0 comparison across five GPUs |
| [Apple M1 Ultra](#apple-m1-ultra) | GPU and Dual-ANE, [kernel timings](#apple-kernel-timings), [release history](#performance-progression) |
| [AMD Radeon RX 9060 XT](#amd-radeon-rx-9060-xt) | Wave32 and hybrid memory |
| [NVIDIA RTX 5090](#nvidia-rtx-5090) · [RTX 3070 Ti](#nvidia-rtx-3070-ti) | Full VRAM and PCIe offload |
| [Intel Arc B390](#intel-arc-b390) | Xe3 XMX and SIMD16 |

**Prefill** measures how fast the model reads a prompt. **Decode** measures how fast it generates subsequent tokens. **MTP** stands for multi-token prediction. The model verifies one or more draft tokens together. `S` counts tokens per step and `B` counts concurrent sequences. Aggregate throughput sums all sequences.

Compare runs with the same model, cache precision, prompt, context length, power settings and draft length. The archived tables cover multiple versions and hardware configurations. They are useful for sizing a workload, but the differences between rows also reflect those test conditions.

## Intel Meteor Lake

Tested with ReleaseFast on a Framework Laptop 13, Core Ultra 7 165H, Xe-LPG integrated graphics, 93 GiB system memory and Mesa ANV 26.3.1 on Linux. The machine was plugged in. The release measurements use the merged code at `7fc9489`. Earlier branch comparisons are labeled separately.

### Decode and prompt processing

Qwen4-35B-A3B used Q8 KV, a 23-token prompt and greedy decoding. Each run generated 128 tokens. The first token comes from prefill, leaving 127 timed decode tokens. The MTP run accepted 58 of 70 drafts.

| v0.10.0 CLI run | Decode time | Tokens/s | IDs matching plain decode |
|---|---:|---:|---:|
| Plain | 6.206 s | 20.47 | Reference |
| MTP, one draft | 4.747 s | 26.75 | 128/128 |

With the SIMD16 ALU path active, `qwen4-gen`, `qwen4-mtp` and the single-request server process 32–512 tokens per prefill call. Longer prompts use successive chunks of up to 512 tokens. Short tails still use batches of up to 16. Logit export reserves the last token for a single-token projection.

The following Q8 results are medians of three invocations of `qwen4-prefill-bench`. Each invocation warms the model, measures the small batches once and averages three single-submit passes. Both methods selected token 271. Final-logit cosine similarity was 0.951352. Large prompt matrix multiplications use FP16 partial sums and can change logits relative to sequential execution.

| Processing a 512-token prompt | Median time | Median tokens/s | Tokens/s range |
|---|---:|---:|---:|
| Batches of up to 16 | 9,436.78 ms | 54.3 | 54.2–55.3 |
| One 512-token submission | 3,037.32 ms | 168.6 | 168.3–170.8 |

**BF16 follow-up.** Two runs of the merged build measured 167.5 and 133.0 tok/s for a single 512-token submission. The pre-merge branch measured 266.4 tok/s in a separate run on the same laptop. The cause of the gap is unresolved. Both builds selected token 271. Treat the older peak figures below as historical measurements.

### Concurrent requests

`qwen4-multibatch-bench` generated 16 tokens per slot with Q8 KV. Eight slots increased total throughput, while each user received fewer tokens per second.

| Slots | Total tokens/s | Tokens/s per user | Time per step | IDs matching solo runs |
|---:|---:|---:|---:|---:|
| 1 | 20.9 | 20.9 | 47.92 ms | 16/16 |
| 2 | 33.8 | 16.9 | 59.11 ms | 32/32 |
| 4 | 45.3 | 11.3 | 88.26 ms | 64/64 |
| 8 | 53.3 | 6.7 | 150.20 ms | 128/128 |

### Verification and rollback

Verification follows the SIMD16 single-token HyperConnection reduction order and uses FP32 affine8 projections through 16 tokens. Partial commits replay the same GatedDeltaNet kernel as verification. These counts compare predictions on the built-in test sequences. They do not establish parity on every prompt.

| v0.10.0 model and cache | Eight-token batches | Rollback keeping three tokens | Mixed two-token commits |
|---|---:|---:|---:|
| Qwen4 BF16 | 16/16 | 13/13 | 20/20 |
| Qwen4 Q8 | 16/16 | 13/13 | 20/20 |
| Inkling-2-Mini | 16/16 | 13/13 | — |

The following timings include the commit step in `qwen4-batch-test` with BF16 KV. Each column represents one run on the same laptop. The 16-token verification path took longer than the original baseline.

| Tokens per step | Before (`3db6be9`) | Tuned branch (`07e2754`) | Merged (`7fc9489`) |
|---:|---:|---:|---:|
| 1 | 51.82 ms | 49.84 ms | 47.42 ms |
| 2 | 63.31 ms | 56.75 ms | 57.51 ms |
| 3 | 77.81 ms | 68.92 ms | 67.64 ms |
| 4 | 87.64 ms | 78.43 ms | 76.80 ms |
| 8 | 163.10 ms | 138.21 ms | 131.58 ms |
| 16 | 254.17 ms | 270.78 ms | 260.92 ms |

### Before and after tuning

The two branch builds used the same Q8 configuration for HTTP and multi-slot tests. Each HTTP result is the median of four local `/v1/completions` requests with MTP enabled and prefix caching disabled. The prompt was `" hello"` repeated 64 times with `temperature=0` and `max_tokens=1`. The timings cover the entire request.

| Branch measurement | Before (`3db6be9`) | After (`07e2754`) |
|---|---:|---:|
| 64-token prompt, one-token response | 780.5 ms | 357.7 ms |
| Eight concurrent slots, aggregate | 48.1 tok/s | 54.2 tok/s |
| Eight concurrent slots vs solo | 101/128 | 128/128 |
| Eight-token verification, BF16 | 14/16 | 16/16 |
| Rollback keeping three tokens, BF16 | 9/13 | 13/13 |

On the same 23-token prompt, plain and single-draft MTP decoding on the tuned branch measured 20.12 and 26.65 tok/s respectively and matched all 128 generated IDs.

### Adaptive expert tiles

Set `NANOVK_ADAPTIVE_MOE=1` to let the GPU group expert work into 8-, 16- and 32-token tiles. The fixed 32-token path remains the default because adaptive tiling showed no consistent advantage.

These are mean prefill times from four alternating trials per configuration in a development build with BF16 KV. Both paths produced identical final logit hashes at every tested length.

| Prompt tokens | Fixed tiles | Adaptive tiles |
|---:|---:|---:|
| 32 | 287.8 ms | 292.0 ms |
| 64 | 350.8 ms | 360.4 ms |
| 128 | 531.8 ms | 526.4 ms |
| 512 | 1,323.7 ms | 1,326.7 ms |

## Run the benchmarks

Build the [ReleaseFast executable](serving.md#build) first. Use the same model files for each comparison. The following commands reproduce the Qwen4 workloads above. Unset `NANOVK_KV_Q8` for the default cache precision on your device.

```bash
N=./zig-out/bin/nanovk
MODEL_DIR="$HOME/models/qwen4-35b-a3b-oq4e-mtp"
IDS="248045,846,198,814,20139,3069,41275,4779,12482,364,436,10673,42903,303,220,17,22157,13,248046,198,248045,74455,198"

"$N" info
"$N" membw 512 20
"$N" xmx-test
NANOVK_ADAPTIVE_MOE=1 "$N" xmx-test
"$N" qwen4-batch-test "$MODEL_DIR"

export NANOVK_WAIT_PLE=1 NANOVK_KV_Q8=1
"$N" qwen4-batch-test "$MODEL_DIR"
"$N" qwen4-prefill-bench "$MODEL_DIR"
NANOVK_ADAPTIVE_MOE=1 "$N" qwen4-prefill-bench "$MODEL_DIR"
"$N" qwen4-multibatch-bench "$MODEL_DIR" 8 16
"$N" qwen4-gen "$MODEL_DIR" "$IDS" 128
"$N" qwen4-mtp "$MODEL_DIR" "$IDS" 128 1
unset NANOVK_WAIT_PLE NANOVK_KV_Q8
```

For Inkling, use the built-in parity sequence or supply token IDs produced by its own tokenizer.

```bash
INKLING="$HOME/models/inkling-2-mini-mlx-4bit"
INK_IDS="200001,200008,12800,315,279,1938,374,264,1546,315,279,4340,13,200007,200008,9906"
./zig-out/bin/nanovk inkling-batch-test "$INKLING"
./zig-out/bin/nanovk inkling-gen "$INKLING" "$INK_IDS" 256
./zig-out/bin/nanovk inkling-mtp "$INKLING" "$INK_IDS" 256 4
```

## Cross-platform summary

Overview across all six tested GPUs (see the individual platform sections below for exact versions and test conditions):

![nanovk v0.11.0 Multi-GPU Comparison](images/qwen4_multi_gpu_comparison.svg)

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

## Apple M1 Ultra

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

## AMD Radeon RX 9060 XT

Measured on Arch/Omarchy Linux (`valimo`: Threadripper PRO 3995WX, 62 GiB RAM, **AMD Radeon RX 9060 XT 16 GB** Navi 44 / `RADV GFX1200`, ~10.6 GiB free VRAM with desktop running, ReBAR enabled).

| Model & Workload | Prior `amd-rdna4` | Unified `main` (`v0.7.0` / `v0.11.1`) | Gain | Notes |
|---|---:|---:|---:|---|
| **Qwen4-35B-A3B** GPU-only `S=512` Prefill (`TILE_T=16`/`BM=128` WMMA) | 1,511.8 tok/s (`338.7 ms`) | **1,715.3 tok/s** (`298.5 ms`, `v0.11.1`) | **+13.5%** | `next_tok=271`, `cos=0.9551`, elastic 34 slabs (`8.51 GiB`, `v0.7.0`: `1,641.5 tok/s`) |
| **Qwen4-35B-A3B** Live SSE File Edit (`temp=0.0`, 1,600 tok, 64K Q8 KV) | 121.45 tok/s | **129.39 tok/s** | **+6.5%** | `spec=98.4%`, `ng=1424/133`, `hot=97.5%`, KV archive 41 MiB in `6.0 ms` (`v0.11.1` elastic 30 slabs: `116.4 tok/s` / 2,200 tok) |
| **Qwen4-35B-A3B** Live SSE Hot Codegen (`temp=0.6`, 384 tok, 64K Q8 KV) | 91.83 tok/s | **98.38 tok/s** | **+7.1%** | 1-submit fused MTP, `spec=85.3%`, `hot=99.5%`, 5,091 slots (`8.39 GiB`; `v0.11.1` elastic 30 slabs + 1 GiB reserve: `84.0–88.5 tok/s`) |
| **Qwen4-35B-A3B** Live `pi` CLI Tool Call + Thinking (`--thinking low`) | 63.4 / 61.4 tok/s (`8.60 s`) | **80.11 / 57.66 tok/s** (`6.77 s`) | **1.27x** | `2,240/4,313` prefix cached, exact values (`v0.11.1`: `74.5 / 65.5 tok/s`) |
| **Qwen4-35B-A3B** Live `opencode` CLI Tool Call (`11.3K` ctx) | 60.4 / 54.7 tok/s | **75.89 / 58.47 tok/s** | **+25.6%** | `8,692/11,339` cached (`3.19 s` pf), KV archive 126.9 MiB in `22.0 ms` (`v0.11.1`: `74.5 / 59.8 tok/s`) |
| **Qwen4-35B-A3B** Live SSE XML Tool Call (`read_file`) | 67.76 tok/s | **67.07 tok/s** (`1.38 s`) | — | Exact `finish=tool_calls` JSON args |
| **Qwen4-35B-A3B** CLI Built-in MTP (`gamma=1`) / Plain `S=1` (pre-rec CB) | 72.04 / 57.47 tok/s | **78.68 / 62.93 tok/s** | **+9.2% / +7.9%** | `hot=96.6–96.8%` across 3 slabs (`4,562–4,820` slots; `v0.11.1` elastic 30 slabs: `72.9 tok/s` MTP) |
| **Inkling-2-Mini** Markov MTP (`gamma=4`, 256 tok) | 30.37 tok/s | **53.50 tok/s** (`v0.11.1`) | **+76.2%** | **256/256 exact** `GEN == MTP`, dual-pool NVFP4+MXFP8 (`8.22 GiB`, `v0.7.0`: `39.07 tok/s`) |
| **Inkling-2-Mini** Plain `S=1` Decode (256 tok) | 34.60 tok/s | **44.28 tok/s** (`v0.11.1`) | **+28.0%** | Dual-pool NVFP4+MXFP8 `HotExpertCache` (`v0.7.0`: `36.64 tok/s`) |
| **VRAM Sustained Bandwidth** (`512 MiB x 20` BDA) | — | **316.3 GB/s** | — | 98.8% of 320 GB/s GDDR6 bus |

## NVIDIA RTX 5090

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

## NVIDIA RTX 3070 Ti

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

## Intel Arc B390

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

## Meteor Lake development history

Measured on Arch/Omarchy Linux (`liekki`: Framework Laptop 13 Intel Core Ultra Series 1, Intel Core Ultra 7 165H, **Intel Arc Graphics (MTL)** Meteor Lake Xe-LPG iGPU without XMX, 93 GiB DDR5 UMA, `70.29 GiB` ANV `DEVICE_LOCAL` heap / `63.26 GiB` available, plugged in `AC=1`).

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

## Performance Progression

### Qwen4-35B-A3B Decode Throughput on Apple M1 Ultra (tok/s)

![Qwen4-35B-A3B Decode Throughput on Apple M1 Ultra (Linux)](images/qwen4_decode_throughput.svg)

### Qwen4-35B-A3B 512-Token Prefill Throughput on Apple M1 Ultra (tok/s)

![Qwen4-35B-A3B 512-Token Prefill Progression on Apple M1 Ultra (Linux)](images/qwen4_prefill_throughput.svg)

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

## Apple kernel timings

Apple M1 Ultra, `qwen4-batch-test` with Q8_0 KV.

| Component | `S=1` Decode | `S=2` MTP Verify | `S=3` MTP Verify | `S=8` Batched | Key Shaders & Optimization |
|---|---:|---:|---:|---:|---|
| `81x` Hyper-Connections | 3.38 ms | **3.56 ms** | **4.96 ms** | **7.55 ms** | `qwen4_hc_norm_down` (`S=1,2`), 33-WG `qwen4_hc_norm_down_s2` (`S>=4` even), `qwen4_hc_up_s2`/`s3` |
| `30x` GatedDeltaNet | 3.37 ms | **4.26 ms** | **5.52 ms** | 13.38 ms | `qmm_affine8_s2`/`s3`, `qwen4_gdn_conv`, 32-lane `qwen4_gdn_delta`, zero-barrier `uvec2` `qwen4_rmsnorm_gated` |
| `10x` FullAttention | 1.10 / 1.67 ms | **1.33 / 1.61 ms** | **1.62 / 1.67 ms** | 3.56 / 3.64 ms | BF16 / Q8_0 (`qwen4_attn_qk_rope_q8`, `qwen4_attn_sdpa{_q8}_g13d` 128-split `coopmat`: `40K S=1/S=2 = 5.98 / 6.12 ms`) |
| `40x` MoE + Shared Expert | 3.78 ms | **5.48 ms** | **7.14 ms** | 16.57 ms | `qwen4_moe_router`, `qwen4_sh_gate_up_s2`/`s3`, `qwen4_moe_down_fused` (UMA) / `*_d` (discrete `HotExpertCache`) |
| `1x` 6-bit LM Head (`248,320 x 2048`) | **1.18 ms** | **1.66 ms** | **2.15 ms** | 4.18 ms | Pure `S=1` 6 KB `qmm_affine6_s12`; dedicated low-register `qmm_affine6_s2` & `qmm_affine6_s3` |
| `1x` Argmax | 0.29 ms | 0.29 ms | 0.29 ms | 0.27 ms | 2-stage 64-WG `uvec4` `qwen4_argmax_fast` (~0.04 ms in-batch) |
| **Full 40-Layer Total (incl. commit)** | **12.02–12.81 ms** | **15.73 ms** (`7.86 ms/tok`) | **21.00–21.29 ms** (`7.00 ms/tok`) | **47.43 ms** (`5.93 ms/tok`) | **`S=16`: `83.31 ms` (`5.21 ms/tok`)** |
