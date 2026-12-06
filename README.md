# omarchy-nano

Native Zig 0.16 + Borealis Vulkan (`VK_KHR_buffer_device_address`) + Dual-ANE (`libane.so`) inference engine for Apple Silicon running Omarchy Linux.

## Verified Results on `hehku` (Apple M1 Ultra `G13D C0`, 64 GB)

### Milestone 0 — Pure-BDA Vulkan Compute & Parity Gate
- **Binary:** Single Zig 0.16 binary with 57 GLSL 460 + BDA compute shaders compiled via `glslc --target-env=vulkan1.3 -O` and embedded via `@embedFile`.
- **Zero descriptor sets:** All kernels pass 64-bit GPU pointers directly via `VK_KHR_buffer_device_address` push constants, eliminating Vulkan's 2 GiB `maxStorageBufferRange` cap and per-step descriptor churn.
- **Sustained DRAM Bandwidth (`512 MiB x 20`, exceeding M1 Ultra SLC):** **719.1 GB/s peak / 709.0 GB/s mean** (89.9% of M1 Ultra's 800 GB/s theoretical ceiling).
- **Kernel Parity vs `omarchy-mlx` (`f3849004`):** `rms_norm` (`max_abs=0.000000`), `qmm_affine4` g=32 & g=64 (`max_abs=0.000000`, `cos=1.00000000`), `qmm_nvfp4` g=16 (`max_abs=0.007812`, `cos=0.99999589`).

### Milestone 1a & 1b — Inkling 2 Mini End-to-End + 8-Token Markov MTP
- **Model:** `Inkling-2-Mini-4bit` (24 physical layers, 3x looped 12-layer core = 48 visits/token, 128 routed experts top-8, NVFP4 layers 0-22 + MXFP8 layer 23, affine4 attention/embed/lm_head, sliding + full relative attention with sinks, depth attention residuals, message gates, static + dynamic short convolutions, 8-token Markov MTP head).
- **Load time:** **5.04 s** (1,137 text tensors, 15.53 GiB across 48 chunked 512 MiB UMA slabs, vision tower skipped).
- **Batched `S=1..8` verify:** Scalar-register weight reuse (`qmm_affine4_s8`), shift-register short-conv (zero AGX stack spills), `SLIDING_RING=1088` O(1) KV rollback, 1-WG expert coalescing for batched NVFP4 MoE (`S=1: 23.93 ms`, `S=4: 44.11 ms`, `S=8: 66.20 ms`).
- **Throughput (256-token Python quicksort, Borealis ICD):**
  - Plain decode (`S=1`): **40.79 tok/s** (`24.51 ms/tok`), 64/64 exact greedy parity vs `omarchy-mlx` (`cos=0.99995589`)
  - Markov MTP (`gamma=3`): **51.99 tok/s** (`19.23 ms/tok`, `56.5%` accept, `2.68 tok/rd`), prefill **119.4 tok/s**, **256/256 exact greedy parity** vs plain decode
  - Comparison on `hehku`: **+61%** faster than `omarchy-mlx` MTP (`32.35 tok/s`) and **3.83x** faster than `llama.cpp` Vulkan (`13.58 tok/s`).

### Milestone 2 — Qwen4-35B-A3B (`qwen4-35b-a3b-oq4e-mtp`) + Fused Multi-Token GDN + Built-in MTP
- **Model:** 40 layers (30x GatedDeltaNet + 10x FullAttention, 256 routed experts top-8 affine4 g=64 + shared expert affine8 g=128 + 81x Hyper-Connections affine8 g=64 + 6-bit affine `lm_head [248320, 2048]` + Layer-1 51B-parameter Per-Layer Embeddings + built-in 1-layer FullAttention+MoE MTP head).
- **Memory & Cold Load:**
  - Zero-copy `mmap` PLE across 128 shards (`MADV_RANDOM` + batch-parallel `MADV_WILLNEED`): core LM occupies only **19.57 GiB** Vulkan heap (**20.04 GiB** with MTP) vs `31.49 GiB` in `mlx-lm`.
  - Cold load: **5.50 s** plain / **5.64 s** with MTP (~5x faster than `mlx-lm`'s ~27 s).
- **Zero-Snapshot Multi-Token GDN Verify (`S=1..16`):**
  - `qwen4_gdn_delta.comp` keeps each `(hv, dv)` row of `state[32, 128, 128]` in 4 scalar registers across all `t = 0..S-1`, with `flags` bit 1 gating state writeback: verify runs with `write_state=0`, and `commitSpec(keep)` advances the exact accepted prefix in **0.57 ms/rd** — eliminating `mlx-lm`'s 1 GB per-round GDN state snapshots.
  - Batched `S=8` parity vs `S=1`: **16/16 exact**; `commitSpec(keep=3)` rollback parity vs `S=1`: **13/13 exact**.
  - Warm full 40-layer latency: `S=1: 15.72 ms` (`63.6 tok/s`), `S=4: 34.76 ms` (`8.69 ms/tok`), `S=8: 56.67 ms` (`7.08 ms/tok`), `S=16: 91.88 ms` (`5.74 ms/tok`, **2.20x** faster than `mlx-lm`'s `201.7 ms`).
- **Throughput (512-token Python quicksort, Borealis ICD):**
  - Plain decode (`S=1`): **60.94 tok/s** (`16.41 ms/tok`), prefill **171.8 tok/s**
  - Built-in MTP (`gamma=2`, single-submit chained drafting): **66.58 tok/s** (`15.02 ms/tok`, `63.6%` accept `286/450`, **512/512 exact parity**)
  - Built-in MTP (`gamma=1`, single-submit): **69.23 tok/s** (`14.44 ms/tok`, `83.2%` accept `232/279`, `commit=0.57 ms/rd`, **512/512 exact parity**)
  - Comparison on `hehku`: **3.81x** faster than `mlx-lm` Qwen4 MTP (`18.17 tok/s`, `from_draft=281/511`).

### Milestone 3a — Dual-ANE (`accel0` + `accel1`) + Borealis GPU Concurrent Contention Baseline
- **Wrapper:** [ane_ctx.zig](src/backend/ane_ctx.zig) dynamically loads `libane.so` (`ANE_LIBANE` or `omarchy-ane-main/libane/libane.so`), maps zero-copy DMA surfaces directly, and reads live kernel hardware counters from `/sys/class/accel/accel{0,1}/device/ane_stats`.
- **Verified on `hehku` (dual H13J ANEs + 64-core G13D Borealis GPU flooding 512 MiB BDA R+W simultaneously):**

| Workload (H13 `.anec`, FP16) | `accel0` solo | `accel1` solo | Dual-ANE solo (`2x` jobs) | Dual-ANE + GPU 700–824 GB/s Flood | Contention Delta | Parity |
|---|---:|---:|---:|---:|---:|---|
| MatVec `[1,512]x[512,512]` | 0.088 ms (56 us hw) | 0.067 ms (48 us hw) | 0.087 ms/pair (1.78x) | **0.069 ms/pair** (GPU 746 GB/s) | **-21.1%** (P0 fabric) | BIT-EXACT |
| GEMM `[256,2048]x[1024,2048]` | 0.236 ms (4.55 TF) | 0.242 ms (4.43 TF) | **0.248 ms/pair (8.65 TF, 1.93x)** | **0.252 ms/pair (8.54 TF)** (GPU 704 GB/s) | **+1.3%** | BIT-EXACT |
| GEMM `[512,512]x[2048,512]` | 0.252 ms (4.26 TF) | 0.239 ms (4.49 TF) | **0.239 ms/pair (9.00 TF, 2.06x)** | **0.248 ms/pair (8.65 TF)** (GPU 775 GB/s) | **+4.0%** | BIT-EXACT |
| GEMM `[512,2048]x[1024,2048]` | 0.629 ms (3.41 TF) | 0.631 ms (3.40 TF) | **0.640 ms/pair (6.71 TF, 1.97x)** | **0.669 ms/pair (6.42 TF)** (GPU 825 GB/s) | **+4.6%** | BIT-EXACT |

### Milestone 3b — Qwen4-35B-A3B Dual-ANE Concurrent Prefill Offload (`S=512`)
- **Compiler & Bank:** [compile_qwen4_ane_se.py](scripts/compile_qwen4_ane_se.py) compiles all 40 Qwen4 Shared Expert layers (`gate+up [256,2048]x[1024,2048]` + `down [256,512]x[2048,512]`, 80 `.anec` files = `240.5 MiB`) via `mil-hwxc --target H13` in **0.31 s**. [qwen4_ane.zig](src/models/qwen4_ane.zig) loads all 160 handles (`accel0` + `accel1`) in **0.18 s** and runs tokens `0..255` on `accel0` and `256..511` on `accel1` concurrently via async Vulkan submit (`submitAsync` / `wait`) while Borealis GPU executes Routed MoE.
- **Verified on `hehku` (512-token prompt, Borealis ICD):**
  - Direct Layer-39 GPU vs. Dual-ANE Shared Expert parity: **cos = 0.999991**, `max_abs = 0.1250`, `nan/inf = 0`.
  - GPU-only `S=512` vs. `S=16x32`: **cos = 1.000000**, `max_abs = 0.0000` (bit-identical).

| Prefill Mode (512 tokens, 40 layers) | Total Time | Throughput | Speedup vs `S=16` | Next Token | Dual-ANE Hardware Telemetry |
|---|---:|---:|---:|---:|---|
| GPU-only `S=16 x 32` | 2656.11 ms | 192.8 tok/s | 1.00x | `271` | — |
| GPU-only `S=512` (M3b baseline) | 2151.64 ms | 238.0 tok/s | 1.23x | `271` | — |
| GPU + Dual-ANE SE `S=512` (M3b baseline) | 1828.31 ms | 280.0 tok/s | 1.45x | `271` | `accel0`: +80 jobs (15.49 ms busy), `accel1`: +80 jobs (15.43 ms busy) |
| GPU-only `S=512` (M3c vectorized tiled GEMMs + MoE coalescing) | 1078.13 ms | 474.9 tok/s | 2.46x | `271` | — |
| **GPU + Dual-ANE SE `S=512` (M3c async overlap)** | **1003.69 ms** | **510.1 tok/s** | **2.65x** (**+82%** vs M3b) | **`271`** | `accel0`: +80 jobs (15.98 ms busy), `accel1`: +80 jobs (15.41 ms busy) |

### Milestone 3c — Vectorized Tiled Prefill GEMMs & Batched MoE Expert Coalescing
- **Shaders:** `qmm_affine8_gemm.comp` (`BM=64, BN=32, BK=16`, 128-bit `vec4` shared-memory loads, 8 FMAs/load, 7 KB smem), `qwen4_hc_up_gemm.comp` (fused tiled HC `up_proj + sigmoid*normed + mean_4`), `qwen4_moe_group.comp` (1-WG 256-expert `TILE_T=32` coalescer, zero atomics), `qwen4_moe_gate_up_gemm.comp` & `qwen4_moe_down_gemm.comp` (vectorized tiled affine4 MoE GEMMs).
- **S=512 GPU component speedups (M3b -> M3c):**
  - `80x HC up_proj+mix`: `186.81 -> 53.28 ms` (**3.51x**)
  - `30x GDN out_proj`: `125.57 -> 60.41 ms` (**2.08x**)
  - `30x GDN in_proj_qkv`: `232.83 -> 113.42 ms` (**2.05x**)
  - `30x GDN in_proj_z`: `116.18 -> 61.09 ms` (**1.90x**)
  - `40x Routed MoE`: `806.68 -> 444.53 ms` (**1.82x**)
  - `10x FullAttention`: `142.30 -> 78.57 ms` (**1.81x**)

### Milestone 4 — Qwen4-35B-A3B DFlash2 Parallel Block-8 Drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`)
- **Architecture:** [qwen4_dflash2.zig](src/models/qwen4_dflash2.zig) + 5 pure-BDA shaders (`qwen4_dflash_tap`, `dflash2_conv`, `dflash2_rope_kv`, `dflash2_sdpa`, `dflash2_topk16`) + lean `qmm_affine6` (lifting plain Qwen4 decode to **62.48 tok/s**).
  - Taps `mean_4(hyper)` at layers `[20, 24, 28, 32, 36]`, projects via `fc + hidden_norm`, injects target K/V into 5 sliding-window (`W=2048`) causal draft layers with dynamic `k=2, g=16` convolutions (`side=0/1`), shares Qwen4's affine8 `embed_tokens` and affine6 `lm_head`, and runs a 2-pass exact GPU top-16 + CPU low-rank (`rank=256`) bigram selector walk over zero-copy mmap'd `predecessor/successor_codebook` (**511.2 MiB** Vulkan weights, **20.0 MiB** KV, **254 MiB** mmap codebooks, `0.10 ms/rd` CPU walk).
  - Fuses target `commitSpec` + DFlash2 KV `inject` + DFlash2 block-8 `draft` into a single Vulkan submit (`7.40 ms/rd`), with adaptive `p_min` confidence truncation (`speculative.cpp` softmax criterion) so the 256-expert MoE target only verifies high-confidence draft tokens.
- **Verified Parity on `hehku`:**
  - 5-layer DFlash2 forward pass vs exact MLX reference: **cos = 0.999933** (selector gate **cos = 0.999952**, **7/7** exact top-1 matches).
  - End-to-end 512-token greedy parity vs plain `qwen4-gen`: **512/512 exact** across all `p_min` settings (`0.00, 0.50, 0.75, 0.80, 0.85`).

| Qwen4-35B-A3B Decode Mode (512 tokens, Borealis ICD) | Throughput | Accept Rate | Avg Emit | Avg Verify `S` | Parity vs Plain |
|---|---:|---:|---:|---:|---|
| Plain `S=1` (`qwen4-gen`, lean `qmm_affine6`) | 62.48 tok/s | — | 1.00 tok/rd | 1.00 | baseline |
| DFlash2 fixed `S=8` (`p_min=0.00`, thinking) | 46.28 tok/s | 29.2% | 3.04 tok/rd | 8.00 | **512/512** |
| DFlash2 adaptive (`p_min=0.80, max_d=4`, thinking) | **65.46 tok/s** | 74.1% | 2.37 tok/rd | 2.84 | **512/512** |
| **DFlash2 adaptive (`p_min=0.85, max_d=4`, direct code)** | **68.49 tok/s** | **80.1%** | 2.44 tok/rd | 2.80 | **512/512** |
| Built-in MTP (`gamma=1`, single-submit) | **68.14–69.23 tok/s** | **85.8%** | 1.86 tok/rd | 2.00 | **512/512** |

### Milestone 5 — Decode Super-Fusion (`77.7 tok/s` MTP) + Apple G13D Hardware `VK_KHR_cooperative_matrix` + Dual-ANE `740.8 tok/s` Prefill
- **Decode Barrier Wall & Kernel Fusion (`1,100 -> 749` dispatches/step, `708 -> 517` barriers/step):**
  - `qwen4_hc_norm_down.comp`: fuses Group RMSNorm (`16 KB` `shared uvec4`) + `down_proj` + `inject_proj` into 1 dispatch (eliminates 81 barriers & 81 4-WG stalls).
  - `qwen4_moe_down_fused.comp`: fuses `down_proj` over all 8 routed experts + weighted combine + `shared_out` + `hc_inject` into 512 WGs (eliminates 40 barriers & `moe_down_tmp` R/W).
  - `qwen4_sh_gate_up.comp`: fuses Shared Expert `gate+up+SiLU*up` (eliminates 40 `silu_mul` dispatches and overlaps `sh_down` with `moe_router(p1)`).
  - Fused `out_mode == 4` (`hyper += bf16(val) * inject`) inside `qmm_affine8*` for `out_proj_gdn` & `o_proj` (eliminates 40 `hc_fuse(mode=2)` dispatches & barriers).
  - Fused `qwen4_gdn_conv.comp` (`mode=2`: `conv1d + SiLU + L2 norm_qk`) and 4-row-per-subgroup `qwen4_gdn_delta.comp` (256 WGs = 1 single wave on 64 cores, 4x `q/k/g/beta` reuse), plus pure-compute barriers in [vk_ctx.zig](src/backend/vk_ctx.zig).
  - Warm full 40-layer latency: `S=1: 13.59 ms` (**73.6 tok/s** ceiling), `S=4: 30.27 ms`, `S=8: 51.86 ms` (**16/16** `S=8` & **13/13** `commitSpec` exact).
  - End-to-end 512-token decode (Borealis ICD, **512/512 exact greedy parity** across plain, MTP, and DFlash2):
    - Built-in MTP (`gamma=1`): **77.70 tok/s** direct code (`90.0%` accept, `12.87 ms/tok`, **4.28x** faster than `mlx-lm` MTP) / **73.53–74.80 tok/s** thinking (`83.2–86.5%` accept).
    - Plain `S=1`: **70.25 tok/s** (warm PLE cache) / **55.93–58.20 tok/s** (cold mmap PLE).
    - DFlash2 adaptive (`max_d=4`): **64.65 tok/s** direct code / **63.33–66.99 tok/s** thinking (**512/512 exact parity**).
- **Hardware `VK_KHR_cooperative_matrix` (`simd_matrix_fmadd32`) + Expanded Dual-ANE Prefill (`S=512`):**
  - Enabled `VK_KHR_cooperative_matrix` + `vulkanMemoryModel` in [vk_ctx.zig](src/backend/vk_ctx.zig) and upgraded all 4 prefill GEMM shaders (`qmm_affine8_gemm`, `qwen4_hc_up_gemm`, `qwen4_moe_gate_up_gemm`, `qwen4_moe_down_gemm`) to Apple G13D hardware `16x16x16 FP16->FP32` `simd_matrix_fmadd32` in dual-`RowMajor` (`W @ X^T`) layout (triggering Borealis's `VEC2` `i16,xy` fragment load fast path on both operands).
  - Added `gl_NumWorkGroups.z` Split-K (`sk=8`) on `hc.down` (`116.9 -> 35.8 ms`, **3.27x**), 2D parallel `gdn_conv + norm_qk` (`2.67 ms`), 4-row-per-subgroup `gdn_delta` (`72.3 -> 37.0 ms`, **1.95x**), and workgroup-uniform `cnt <= 16` fast path + native FP16 affine4 dequant on MoE GEMMs (`444.5 -> 292.5 ms`).
  - Vectorized Dual-ANE staging (`NEON f32x8` minimax `fastExp8` SiLU + 128-bit DMA loads, cutting `SE` wall time `162 -> 42 ms`) and expanded Dual-ANE offload via [compile_qwen4_ane_gdn_z.py](scripts/compile_qwen4_ane_gdn_z.py) to run **both** 40x Shared Expert AND 30x GDN `in_proj_z` (**220 live H13J handles**, `386.5 GFLOPs` offloaded concurrently with GPU).

| Prefill Mode (512 tokens, 40 layers, Borealis ICD) | Total Time | Throughput | Speedup vs `S=16` | Next Token | Dual-ANE Telemetry |
|---|---:|---:|---:|---:|---|
| GPU-only `S=16 x 32` | 2708.92 ms | 189.0 tok/s | 1.00x | `271` | — |
| GPU-only `S=512` (M3c baseline) | 1078.13 ms | 474.9 tok/s | 2.51x | `271` | — |
| GPU + Dual-ANE SE `S=512` (M3c baseline) | 1003.69 ms | 510.1 tok/s | 2.70x | `271` | `accel0/1`: +80 jobs each (`~15.5 ms` busy) |
| **GPU-only `S=512` (M5 `coopmat` + Split-K + parallel GDN)** | **738.86 ms** | **693.0 tok/s** | **3.67x** | **`271`** | — |
| **GPU + Dual-ANE SE + GDN-Z `S=512` (M5 async overlap)** | **691.11 ms** | **740.8 tok/s** | **3.92x** (**+45%** vs M3c) | **`271`** | `accel0`: +110 jobs (`37.42 ms`), `accel1`: +110 jobs (`37.35 ms`) |

### Milestone 6 — All-Zig OpenAI/SSE Server (`omarchy-nano serve`) + `83.66 tok/s` MTP Decode & `834.7 tok/s` Dual-ANE Prefill
- **Pure-Zig OpenAI/SSE Server (OpenCode & Pi ready, zero Python runtime):**
  - [tokenizer.zig](src/tokenizer.zig) + [unicode_tables.zig](src/unicode_tables.zig): Native Zig 0.16 Qwen4 Tiktoken BPE tokenizer (`248,320` vocab loaded in **21.0 ms**, **9/9 exact** encode + roundtrip decode parity vs HuggingFace `Qwen4Tokenizer`, pure-Zig pre-tokenizer regex scanner, anti-injection special-token handling, streaming UTF-8 `StreamDecoder`).
  - [chat_template.zig](src/chat_template.zig): Exact `Qwen4ChatEncoder` (matching `encoding_qwen4.py`: `enable_thinking` / `reasoning_effort` / `preserve_thinking`, `developer -> system`, tool-result reordering, `# Tools` XML schema injection, tight `<think>...</think>`), token-ID-driven `Qwen4StreamParser`, and schema-coerced XML `<function=...><parameter=...>` tool-call parser (**3/3 exact** self-test + live E2E).
  - [sampler.zig](src/sampler.zig): O(V) single-pass BF16 top-K / top-P / min-P / temperature / repetition-penalty sampler + exact Leviathan/Chen `sampleResidual` for non-greedy (`temp > 0`) MTP speculative rejection sampling.
  - [server.zig](src/server.zig): Native POSIX HTTP/1.1 + SSE server (`/health`, `/v1/models`, `/v1/chat/completions`, `/chat/completions`, `/v1/completions`, CORS, `Content-Length` + chunked transfer encoding up to 32 MiB, `: keepalive` during prefill, `reasoning_content`, `tool_calls`, `stream_options.include_usage`, 3-slot 185 MiB monotonic Prefix KV/GDN cache, Dual-ANE `S=512` chunked prefill when `--anec-dir` is given, built-in MTP `gamma=1` with greedy & exact rejection sampling).
  - **Live E2E Verified (OpenCode & Pi protocol):** Cold server start **~6.0 s** (Qwen4 + MTP + 220 Dual-ANE handles + 248K vocab + background PLE warmup), direct SSE, thinking `reasoning_content` SSE with `temp=0.6` rejection sampling, schema-coerced `tool_calls` SSE, and multi-turn Prefix KV/GDN cache hits (`248/265` cached tokens, **143.4 ms TTFT**).
- **M6 Silicon Performance Maximization (`83.66 tok/s` MTP, `834.7 tok/s` Prefill, `5.52 s` Cold Load):**
  - **Direct-Register `frag_rc` Q4 `BK=64` Cooperative-Matrix MoE GEMMs** (`qwen4_moe_gate_up_gemm.comp`, `qwen4_moe_down_gemm.comp`): Eliminated `sWG`/`sWU`/`sW`/`sOut` shared-memory staging completely (4.6 KB smem -> 6 WGs/core on Apple G13D), cutting `40x MoE grp+gate_up` `204.01 -> 148.16 ms` (`-55.9 ms`) and `40x MoE down_gemm` `88.53 -> 70.12 ms` (`-18.4 ms`), plus O(1) 256-bin shared-memory atomic-histogram `qwen4_moe_group.comp`.
  - **Concurrent `mtpCommitAndDraft` + Decode Fast Paths:** Fused `recordCommitSpec` + `recordMtpStep` into 1 barrier-free submit (`commit: 0.60 -> 0.01 ms/rd`), added super-fused `recordMtpStep`, dedicated `s_cnt == 1/2` branch-free paths in `qmm_affine8_s8` / `qmm_affine6` / `qmm_affine4_s8`, and shift-based zero-`udiv` group indexing in `qmm_affine4*`.
  - **Background PLE Warmup:** `MADV_HUGEPAGE` + non-blocking `MADV_POPULATE_READ` background thread + atomic `warmed` fast-path skipping 48 `madvise` syscalls/token once resident (cold Qwen4 load **`5.52 s`** vs `15.45 s` synchronous warmup).

| Qwen4-35B-A3B Benchmark (Borealis ICD + Dual-ANE) | M5 Baseline | M6 Final | Delta / Parity |
|---|---:|---:|---|
| `S=512` Prefill (GPU-only) | 693.0 tok/s (`738.86 ms`) | **763.3 tok/s** (`670.74 ms`) | **+10.1%**, `next_tok=271` |
| `S=512` Prefill (GPU + Dual-ANE SE+GDN-Z) | 740.8 tok/s (`691.11 ms`) | **831.0–834.7 tok/s** (`613.4–616.1 ms`) | **+12.7%** (**4.34x** vs `S=16`), `next_tok=271` |
| Plain `S=1` Decode (512 tok) | 55.9–70.2 tok/s | **67.44–68.78 tok/s** (`14.54–14.83 ms/tok`) | consistent warm PLE |
| Built-in MTP Decode — Direct Code (512 tok) | 77.70 tok/s (`12.87 ms/tok`) | **83.66 tok/s** (`11.95 ms/tok`, `90.0%` accept) | **+7.7%** (**4.60x** vs `mlx-lm`), **512/512 exact** |
| Built-in MTP Decode — Thinking (512 tok) | 73.53–74.80 tok/s | **81.02 tok/s** (`12.34 ms/tok`, `83.2%` accept) | **+8.3–10.2%**, **512/512 exact** |
| Inkling-2-Mini Markov MTP (`gamma=3`, 256 tok) | 51.99 tok/s (quicksort) | **74.57 tok/s** (`88.5%` accept, `verify=43.32 ms/rd`) | **256/256 exact** |

## Build & Verify

```bash
zig build -Doptimize=ReleaseFast

export VK_DRIVER_FILES=/home/mikko/src/mesa-borealis-icd/build/src/asahi/vulkan/asahi_icd.aarch64.json
export AGX_HOIST_ADDR=1
export AGX_SMART_WAITS=1

./zig-out/bin/omarchy-nano info
./zig-out/bin/omarchy-nano membw 512 20
./zig-out/bin/omarchy-nano ane-info
./zig-out/bin/omarchy-nano ane-bench /home/mikko/src/qwen4-ane-work/env_prefill/envpack_guN256/out/program-0.anec 80 1.073741824
./zig-out/bin/omarchy-nano tok-test /home/mikko/models/qwen4-35b-a3b-oq4e-mtp
./zig-out/bin/omarchy-nano serve /home/mikko/models/qwen4-35b-a3b-oq4e-mtp --host 127.0.0.1 --port 8098 --anec-dir /home/mikko/src/qwen4-ane-work/se_prefill_s256
./zig-out/bin/omarchy-nano qwen4-prefill-bench /home/mikko/models/qwen4-35b-a3b-oq4e-mtp /home/mikko/src/qwen4-ane-work/se_prefill_s256
./zig-out/bin/omarchy-nano qwen4-dflash2 /home/mikko/models/qwen4-35b-a3b-oq4e-mtp /home/mikko/models/qwen4-35b-a3b-dflash2 "<ids_csv>" 512 0.85 4
~/.venvs/mlx-qwen4/bin/python tests/parity_mlx.py ./zig-out/bin/omarchy-nano
~/.venvs/mlx-qwen4/bin/python tests/verify_inkling2_mlx.py
./zig-out/bin/omarchy-nano qwen4-batch-test /home/mikko/models/qwen4-35b-a3b-oq4e-mtp
```
