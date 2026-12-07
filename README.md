# nanovk

**Zero-dependency Zig 0.16 + Vulkan BDA (`VK_KHR_buffer_device_address`) + Dual-ANE (`libane.so`) local LLM inference engine and OpenAI/SSE server built from scratch for Apple Silicon on Linux.**

`nanovk` compiles into a single self-contained native binary with **64 embedded GLSL 460 compute shaders**, zero Vulkan descriptor sets, hardware `VK_KHR_cooperative_matrix` (`simd_matrix_fmadd32`) on Apple G13D (Mesa/Asahi Borealis), concurrent Dual-ANE (`accel0` + `accel1`) prefill offload, and a native Zig OpenAI-compatible HTTP/SSE server (Tiktoken BPE tokenizer, ChatML/thinking/XML tool-calling, prefix KV+GDN caching, GPU top-K candidate compaction, and exact speculative rejection sampling) with zero Python runtime dependencies.

---

## Headline Benchmarks (Apple M1 Ultra `G13D C0`, 64 GB UMA, Omarchy Linux)

All throughput numbers were measured end-to-end on Linux (`linux-asahi`, Mesa Borealis Vulkan ICD, `AGX_HOIST_ADDR=1 AGX_SMART_WAITS=1`) with **100% bit-exact greedy parity** verified between plain decode (`S=1`) and speculative MTP decode (`GEN == MTP`).

| Model & Workload | `nanovk` v0.1.1 | Baseline Comparison | Speedup | Parity / Accuracy |
|---|---:|---|---:|---|
| **Qwen4-35B-A3B** Built-in MTP (`gamma=1`, Thinking, 512 tok) | **104.17 tok/s** (`9.60 ms/tok`) | `mlx-lm` Qwen4 MTP (`18.17 tok/s`) | **5.73x** | 512/512 exact (`88.2%` accept) |
| **Qwen4-35B-A3B** Built-in MTP (`gamma=1`, Direct Code, 512 tok) | **103.90 tok/s** (`9.62 ms/tok`) | `mlx-lm` Qwen4 MTP (`18.17 tok/s`) | **5.72x** | 512/512 exact (`88.2%` accept) |
| **Qwen4-35B-A3B** Live SSE Server (`temp=0.6`, 512 tok, `--max-ctx 32768`) | **102.95 tok/s** (`0.325 s` TTFT) | `v0.1.0` server (`67.9 tok/s`, `0.65 s` TTFT) | **1.52x** | Exact MTP rejection (`96.2%` accept) |
| **Qwen4-35B-A3B** Plain `S=1` Decode (512 tok) | **79.60 tok/s** (`12.56 ms/tok`) | M2 initial Vulkan (`60.94 tok/s`) | **1.31x** | 16/16 `S=8`, 13/13 `commitSpec` |
| **Qwen4-35B-A3B** Dual-ANE + GPU `S=512` Prefill | **857.7–862.0 tok/s** (`594–597 ms`) | GPU `S=16` (`192.8 tok/s`) | **4.47x** | `next_tok=271`, `cos=0.968` |
| **Qwen4-35B-A3B** GPU-only `S=512` Prefill (`coopmat`) | **777.7 tok/s** (`658.3 ms`) | GPU `S=16` (`192.8 tok/s`) | **4.03x** | `next_tok=271`, `cos=0.971` |
| **Qwen4-35B-A3B** Cold Load (Trunk + MTP, mmap PLE) | **5.6–6.2 s** (`20.04 GiB` heap) | `mlx-lm` (`~27 s`, `31.49 GiB`) | **~4.5x faster** | Zero-copy 128-shard PLE mmap |
| **Inkling-2-Mini** Markov MTP (`gamma=4`, 256 tok) | **112.09 tok/s** (`8.92 ms/tok`) | `omarchy-mlx` (`32.35 tok/s`) / `llama.cpp` (`13.58 tok/s`) | **3.46x / 8.25x** | 256/256 exact (`100%` accept) |
| **Inkling-2-Mini** Plain `S=1` Decode (256 tok) | **40.79 tok/s** (`24.51 ms/tok`) | `llama.cpp` Vulkan (`13.58 tok/s`) | **3.00x** | 64/64 exact vs MLX (`cos=0.99996`) |
| **UMA Sustained Bandwidth** (`512 MiB x 20` BDA) | **719.1 GB/s peak** (`709.0 GB/s` mean) | 800 GB/s M1 Ultra theoretical | **89.9% peak** | Exceeds M1 Ultra SLC |

---

## AMD RDNA 4 Discrete GPU Benchmarks (`amd-rdna4` Branch — RX 9060 XT 16 GB, Mesa RADV 26.2.5)

Measured on Arch/Omarchy Linux (`valimo`: Threadripper PRO 3995WX, 62 GiB RAM, **AMD Radeon RX 9060 XT 16 GB** Navi 44 / `RADV GFX1200`, ~10.6 GiB free VRAM with desktop running, ReBAR enabled).

| Model & Workload | Unmodified Wave64 (`3910b09`) | Wave32 Baseline (`2f5609e`) | `amd-rdna4` Optimized | Notes |
|---|---:|---:|---:|---|
| **Qwen4-35B-A3B** Live SSE File Edit (`temp=0.0`, 1600 tok, 64K Q8 KV) | — | — | **121.45 tok/s** | `spec=98.4%`, `ng=1424/133` O(1) suffix lookup, `hot=96.6%` |
| **Qwen4-35B-A3B** Live SSE Hot Codegen (`temp=0.6`, 384 tok, 64K Q8 KV) | — | — | **91.83 tok/s** | `spec=80.4%`, `hot=98.7%`, `123 ms` prefill |
| **Qwen4-35B-A3B** CLI Built-in MTP (`gamma=1`, 256 tok Zig) | corrupt | 58.70 tok/s (`hot=82.5%`) | **72.04 tok/s** (`+22.7%`) | `hot=96.6%` (4,562 slots / 7.52 GiB across 3 slabs) |
| **Qwen4-35B-A3B** CLI Plain `S=1` Decode (256 tok Zig) | corrupt | 49.22 tok/s (`hot=80.8%`) | **57.47 tok/s** (`+16.8%`) | `hot=96.8%` (4,820 slots / 7.94 GiB across 3 slabs) |
| **Qwen4-35B-A3B** GPU-only `S=512` Prefill (`coopmat` WMMA) | — | — | **1,511.8 tok/s** (`338.7 ms`) | 6.37x over `S=16` (`237.3 tok/s`), `next_tok=271` |
| **Qwen4-35B-A3B** Live `pi` CLI Codegen & Agentic Tool Calls | — | — | **76.5 / 61.4 tok/s** | 91.5% prefix KV cache hit (`8.60 s` full read+answer) |
| **Qwen4-35B-A3B** Live `opencode` CLI Codegen & Tool Calls | — | — | **58.1 / 60.4 tok/s** | `8,689/11,336` prefix cached, `100%` MTP accept |
| **Inkling-2-Mini** Markov MTP (`gamma=1`, 256 tok Zig) | crash (`-4`) | — | **36.46 tok/s** | `hot=98.7%` (NVFP4 multi-slab cache), `draft=3.17 ms` |
| **Inkling-2-Mini** Markov MTP (`gamma=4`, 256 tok Zig) | crash (`-4`) | 8.17 tok/s (diverged) | **30.37 tok/s** (**3.72x**) | **256/256 exact** `GEN == MTP` parity |
| **Inkling-2-Mini** Plain `S=1` Decode (256 tok Zig) | corrupt (`2 2 2`) | 19.56 tok/s (19.2 s load) | **34.60 tok/s** (**+76.9%**) | `hot=96.9%` (1,902/2,944 slots / 7.93 GiB), `7.9 s` load |
| **VRAM Sustained Bandwidth** (`512 MiB x 20` BDA) | — | — | **316.3 GB/s** | 98.8% of 320 GB/s GDDR6 bus |

### Key AMD RDNA 4 / Mesa RADV Engineering Notes (`amd-rdna4`)

1. **Vulkan 1.3 `subgroupSizeControl` Wave32 Enforcement:** RADV GFX1200 defaults to Wave64 (`subgroupSize = 64`), which broke shaders assuming 32-lane subgroups. Enabling `subgroupSizeControl` + `computeFullSubgroups` and chaining `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo{ .requiredSubgroupSize = 32 }` onto compute pipelines restores exact Wave32 execution and full `16x16x16` WMMA cooperative matrix throughput.
2. **Multi-Slab 64-bit BDA `HotExpertCache` (Bypassing RADV's 4 GiB `maxBufferSize`):** RADV caps single Vulkan allocations at `4.00 GiB - 4 B`. Upgrading both Qwen4 (`SLOT_BYTES = 0x1a7000`) and Inkling-2-Mini (`SLOT_BYTES = 0x445800`) hot expert caches to store direct 64-bit BDA addresses across up to 8 slabs fills all available VRAM (~7.4–7.9 GiB, 96.6–98.7% VRAM hit rate) on 16 GB discrete GPUs.
3. **Discrete-GPU Memory & TTM Policies:** Prefer `HOST_CACHED` GTT for host-resident MoE slabs, keep MTP MoE & Inkling Layer 23 MXFP8 + scratch/KV/conv buffers in `DEVICE_LOCAL` VRAM with explicit `barrierTransferToCompute()` barriers, skip background 14 GiB PLE `MADV_POPULATE_READ` warmup on discrete hosts (avoids swap thrashing; opt-in via `NANOVK_WAIT_PLE=1`), and retry `VK_EXT_memory_budget` once after 150 ms to avoid stale `amdgpu` TTM reclaim readings on back-to-back runs.
4. **OpenCode & Pi Serving Ready:** Added O(1) multi-length suffix prompt-lookup (`src/prompt_lookup.zig`) with KV-only MTP catchup, advertised `qwen4-35b-a3b` on `/v1/models`, and mapped standard OpenAI `reasoning_effort` aliases (`none`, `minimal`, `medium`) alongside `off`/`low`/`high`/`xhigh`.

---

## Performance Progression

### Qwen4-35B-A3B Decode Throughput (512 tokens, tok/s)

![Qwen4-35B-A3B Decode Throughput on Apple M1 Ultra (Linux)](docs/images/qwen4_decode_throughput.svg)

### Qwen4-35B-A3B 512-Token Prefill Throughput (tok/s)

![Qwen4-35B-A3B 512-Token Prefill Progression on Apple M1 Ultra (Linux)](docs/images/qwen4_prefill_throughput.svg)

### Live OpenAI/SSE Server Benchmarks (`v0.1.0` vs `v0.1.1`, `--max-ctx 32768`)

In `v0.1.1`, adding GPU threshold candidate compaction (`qwen4_cand_compact.comp`, scanning 248K BF16 logits in ~0.025 ms on GPU instead of 3x248K on CPU per MTP round), lazy `resetCache()` (skipping 704 MiB of unused KV zeroing), short-prompt batched prefill up to 64 tokens, batched SSE pair flushing, and post-`[DONE]` prefix snapshots closed the gap between sampled live HTTP/SSE serving and peak CLI throughput:

| Live HTTP/SSE Workload (`:8098`) | `v0.1.0` Server | `v0.1.1` Server | Notes |
|---|---:|---:|---|
| Direct code (`temp=0.6`, 512 tok, SSE) | 67.9 tok/s (`0.65 s` TTFT) | **102.95 tok/s** (`0.325 s` TTFT) | `96.2%` MTP accept, `5.30 s` total |
| Direct code (`temp=0.0`, 512 tok, SSE) | ~88–92 tok/s (`0.65 s` TTFT) | **98.10 tok/s** (`0.303 s` TTFT) | `95.4%` MTP accept, `5.52 s` total |
| Thinking ON (`temp=0.6`, math/logic, SSE) | 66.3 tok/s (`2.60 s`) | **111.61 tok/s** (`0.357 s` TTFT) | `97.2%` MTP accept, `1.00 s` total |
| Tool call (`temp=0.6`, XML `read_file`) | 71.9 tok/s (`1.64 s`) | **109.45 tok/s** (`1.16 s` total) | `95.2%` MTP accept, structured `tool_calls` |
| Multi-turn Prefix KV+GDN cache hit | — | **100.94 tok/s** (`0.265 s` TTFT) | `337/368` prompt tokens cached (2.7x faster TTFT) |

---

## System Architecture

```mermaid
flowchart LR
    Client["OpenAI / OpenCode / Pi Client"] -->|"HTTP/1.1 + SSE"| Server["server.zig\nAll-Zig HTTP + SSE + Prefix KV/GDN Cache"]
    Server --> Tok["tokenizer.zig + chat_template.zig\n248K Tiktoken BPE + ChatML + XML Tools"]
    Server --> Samp["sampler.zig\nTop-K / Top-P / Min-P + Exact Rejection Sampling"]
    Tok --> Engine["models/qwen4.zig & inkling2.zig\nPure-BDA Graph + O(1) Ping-Pong GDN MTP"]
    Samp --> Engine

    Engine -->|"VK_KHR_buffer_device_address\nZero Descriptor Sets"| GPU["Apple G13D 64-Core GPU\n64 Embedded GLSL 460 + coopmat Shaders"]
    Engine -->|"submitAsync() + Persistent Session\n220 Live H13J .anec Handles"| ANE["Dual Apple Neural Engines\n/dev/accel/accel0 + accel1 (libane.so)"]
    Engine -->|"Zero-Copy mmap + MADV_HUGEPAGE\nBackground MADV_POPULATE_READ"| PLE["51B-Param Per-Layer Embeddings\n128 Shards (No GPU Heap Copy)"]

    GPU --- UMA[("64 GB Unified Memory\n512 MiB BDA Slabs · 719 GB/s")]
    ANE --- UMA
    PLE --- UMA
```

### O(1) Zero-Cost Ping-Pong GDN Speculative Commit (M7)

Instead of snapshotting 60 MiB–1 GiB of GatedDeltaNet recurrent states every speculative round or re-running 30 `gdn_delta` dispatches on every accepted draft, `nanovk` allocates a double-buffered GDN state slab (`2 x 60 MiB`). During `S=2` verification, `qwen4_gdn_delta.comp` reads the active state half and writes the post-`S` state into the alternate half:

```mermaid
sequenceDiagram
    participant CPU as CPU Coordinator
    participant GPU as Apple G13D GPU
    participant GDN as GDN Ping-Pong State (A / B)

    CPU->>GPU: Submit 1: Verify [anchor, draft] (S=2, ~16.17 ms)
    GPU->>GDN: Read active half A -> compute t=0, t=1 in registers
    GPU->>GDN: Write post-S state to alt half B (half A untouched)
    GPU-->>CPU: Verified tokens [v0, v1]

    alt Draft accepted (v0 == draft, ~88.2% of rounds)
        CPU->>GDN: Flip 1 bit (active = B) — 0.000 ms, 0 GPU dispatches!
        CPU->>GPU: Submit 2: MTP Draft step (S=2 -> next draft, ~1.85 ms)
    else Draft rejected (~11.8% of rounds)
        CPU->>GPU: Submit 2: MTP Draft (S=1) + fallback commitSpec(A -> A, keep=1)
    end
```

---

## Detailed Kernel Breakdown

### Qwen4-35B-A3B Decode Latency Breakdown (`qwen4-batch-test`, 40 layers)

| Component | `S=1` Decode | `S=2` MTP Verify | `S=8` Batched | Key Shaders & Optimization |
|---|---:|---:|---:|---|
| `81x` Hyper-Connections | 3.71 ms | **3.66 ms** | 10.50 ms | `qwen4_hc_norm_down` (128-bit `Uvec4BufRO` + XOR-swizzled 16 KB `s_norm`), `qwen4_hc_up_s2` |
| `30x` GatedDeltaNet | 3.39 ms | **4.31 ms** | 13.72 ms | `qmm_affine8_s2` (128-bit 4-at-a-time), `qwen4_gdn_conv` (mode=2), `qwen4_gdn_delta` (`Vec4BufRW` 128-bit state) |
| `10x` FullAttention | 1.09 ms | **1.38 ms** | 3.59 ms | `qmm_affine8_s2`, fused `qwen4_attn_qk_rope`, Split-K `qwen4_attn_sdpa` + fused `o_proj` HC inject |
| `40x` MoE + Shared Expert | 3.76 ms | **5.58 ms** | 16.54 ms | `qwen4_moe_router` (S-pair + 1-sg top-8), `qwen4_sh_gate_up_s2`, `qwen4_moe_gate_up`, `qwen4_moe_down_fused` |
| `1x` 6-bit LM Head (`248,320 x 2048`) | **1.13–1.20 ms** | **1.59–1.71 ms** | 4.37 ms | Pure `S=1` 6 KB coalesced `qmm_affine6_s12`; 0-smem max-occupancy `qmm_affine6` on `S>=2` |
| `1x` Argmax | 0.29 ms | 0.20–0.30 ms | 0.33 ms | 2-stage 64-WG `uvec4` `qwen4_argmax_fast` (~0.04 ms in-batch) |
| **Full 40-Layer Total (incl. commit)** | **12.20 ms** | **15.90 ms** (`7.95 ms/tok`) | **51.72 ms** (`6.46 ms/tok`) | `750` dispatches / `518` barriers per step |

### Qwen4-35B-A3B `S=512` Prefill Component Breakdown (GPU-only vs Dual-ANE)

| Component (`S=512`, 40 layers) | M3b Baseline | M3c Tiled | M5 `coopmat` | M7 Final | Notes |
|---|---:|---:|---:|---:|---|
| `80x` HC (`norm + down + inj + up`) | ~320 ms | ~170 ms | 85.1 ms | **84.46 ms** | Split-K (`sk=8`) `qmm_affine8_gemm` + `qwen4_hc_up_gemm` |
| `30x` GDN (`qkv + z + conv + delta + out`) | ~550 ms | ~310 ms | 210.0 ms | **206.90 ms** | `30x in_proj_z` (`42.02 ms`) offloaded to Dual-ANE in overlap mode |
| `10x` FullAttention | 142.30 ms | 78.57 ms | 61.5 ms | **59.48 ms** | Causal tiled FlashAttention-2 `coopmat` (`qwen4_attn_flash`) |
| `40x` MoE Router | — | — | 17.5 ms | **11.02 ms** | `qwen4_moe_router_gemm` (`coopmat` BF16->FP16) |
| `40x` Routed MoE (`grp + gate_up + down`) | 806.68 ms | 444.53 ms | 292.5 ms | **214.81 ms** | Direct-register `frag_rc` Q4 `BK=64` + `vkCmdDispatchIndirect` |
| `40x` Shared Expert | — | — | 28.0 ms | **26.55 ms** | Offloaded to Dual-ANE concurrently with Routed MoE |
| **Total GPU-only `S=512`** | 2151.64 ms (238 tok/s) | 1078.13 ms (475 tok/s) | 738.86 ms (693 tok/s) | **658.34 ms (777.7 tok/s)** | Single Vulkan submit, `cos=0.971` vs `S=16` |
| **Total GPU + Dual-ANE `S=512`** | 1828.31 ms (280 tok/s) | 1003.69 ms (510 tok/s) | 691.11 ms (741 tok/s) | **594–597 ms (857.7–862.0 tok/s)** | Persistent 1-thread `Session`, 220 H13J handles |

### Dual-ANE (`accel0` + `accel1`) Concurrent GPU Flood Contention Matrix

Measured with both H13J ANEs running FP16 `.anec` kernels while all 64 G13D GPU cores simultaneously saturate UMA at 704–825 GB/s:

| Workload (H13 `.anec`, FP16) | `accel0` solo | `accel1` solo | Dual-ANE solo (`2x`) | Dual-ANE + GPU 700–825 GB/s Flood | Contention Delta | Parity |
|---|---:|---:|---:|---:|---:|---|
| MatVec `[1,512]x[512,512]` | 0.088 ms | 0.067 ms | 0.087 ms/pair (1.78x) | **0.069 ms/pair** (GPU 746 GB/s) | **-21.1%** | BIT-EXACT |
| GEMM `[256,2048]x[1024,2048]` | 0.236 ms (4.55 TF) | 0.242 ms (4.43 TF) | **0.248 ms/pair (8.65 TF)** | **0.252 ms/pair (8.54 TF)** (GPU 704 GB/s) | **+1.3%** | BIT-EXACT |
| GEMM `[512,512]x[2048,512]` | 0.252 ms (4.26 TF) | 0.239 ms (4.49 TF) | **0.239 ms/pair (9.00 TF)** | **0.248 ms/pair (8.65 TF)** (GPU 775 GB/s) | **+4.0%** | BIT-EXACT |
| GEMM `[512,2048]x[1024,2048]` | 0.629 ms (3.41 TF) | 0.631 ms (3.40 TF) | **0.640 ms/pair (6.71 TF)** | **0.669 ms/pair (6.42 TF)** (GPU 825 GB/s) | **+4.6%** | BIT-EXACT |

---

## Key Apple Silicon / AGX Engineering Insights

1. **Zero-Descriptor Pure-BDA Architecture:** Passing 64-bit GPU pointers directly in push constants (`VK_KHR_buffer_device_address`) removes Vulkan's 2 GiB `maxStorageBufferRange` limit, eliminates descriptor set management, and lets all weights live in ~46 contiguous 512 MiB UMA slabs with 256-byte alignment.
2. **Static Register Allocation on Apple G13D (AGX):** AGX allocates registers statically for the heaviest branch in a shader. Folding multi-token `S=2..8` branches into an `S=1` kernel inflates register pressure and cuts occupancy even when `S=1` runs. Splitting hot decode kernels into lean single-purpose pipelines (`qmm_affine8`, `qmm_affine8_s2`, `qmm_affine8_s8`, `qmm_affine6_s12`, `qwen4_hc_up_s2`, `qwen4_sh_gate_up_s2`) delivered major gains on both `S=1` and `S=2`.
3. **128-bit Vectorization Without Register Spills:** Upgrading affine8 weights to `Uvec4BufRO` (16 uint8s per load, halving weight and scale/bias loads) paired with 4-at-a-time unpacking on `S=2`, plus `Vec4BufRW` 128-bit loads/stores for the 60 MiB GDN recurrent state, boosted bandwidth utilization while keeping bit-exact FP32 reduction order across `S=1`, `S=2`, and `S=8`.
4. **Hardware `VK_KHR_cooperative_matrix` (`simd_matrix_fmadd32`) + Direct-Register Q4:** Storing both GEMM operands in dual-`RowMajor` (`W @ X^T`) triggers Borealis's `VEC2 i16,xy` fragment load fast path. Unpacking Q4 MoE weights directly into cooperative-matrix registers (`frag_rc`, `BK=64`) eliminated shared-memory weight staging (4.6 KB smem -> 6 WGs/core) and cut `40x` MoE prefill by `-74 ms`.
5. **100% DRM-Safe Dual-ANE Overlap:** Rather than spinning inside GPU compute shaders (which can trip the Asahi DRM scheduler watchdog if an ANE die throttles), `qwen4_ane.zig` uses async Vulkan submits (`submitAsync` / `wait`) paired with a persistent 1-thread `AneSharedExpertBank.Session` driving `accel0` and `accel1` in lockstep across token halves `0..255` and `256..511`.
6. **Zero-Copy mmap PLE + Non-Blocking Warmup:** Qwen4's 51B-parameter Per-Layer Embeddings stay zero-copy `mmap`'d across 128 safetensors shards (`MADV_HUGEPAGE`), cutting GPU heap usage from `31.49 GiB` to `20.04 GiB`. A background `MADV_POPULATE_READ` thread warms pages after instant startup (`~5.6 s`), flipping an atomic `warmed` flag that bypasses per-token `madvise` syscalls during steady-state serving.

---

## Supported Models & Features

- **Qwen4-35B-A3B (`qwen4-35b-a3b-oq4e-mtp`):**
  - 40 layers: 30x GatedDeltaNet + 10x FullAttention, 256 routed experts (top-8, affine4 `g=64`), shared expert (affine8 `g=128`), 81x Hyper-Connections (affine8 `g=64`), 6-bit affine `lm_head [248320, 2048]`, Layer-1 51B-parameter Per-Layer Embeddings.
  - Built-in 1-layer FullAttention+MoE MTP speculative decoding (`gamma=1` and `gamma=2`, greedy & exact Leviathan/Chen rejection sampling).
  - Optional DFlash2 parallel block-8 drafter (`qwen4_dflash2.zig`) with adaptive `p_min` confidence truncation (**512/512 exact parity**).
  - Optional Dual-ANE prefill offload (`--anec-dir`) for all 40 Shared Expert layers + 30 GDN `in_proj_z` projections.
- **Inkling-2-Mini (`inkling-2-mini-mlx-4bit`):**
  - 24 physical layers (3x looped 12-layer core = 48 visits/token), 128 routed experts top-8 (NVFP4 layers 0–22 + MXFP8 layer 23), sliding + full relative attention with sinks, depth attention residuals, message gates, static + dynamic short convolutions, and 8-token Markov MTP head.
- **Native OpenAI/SSE Server (`nanovk serve`):**
  - Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /chat/completions`, `POST /v1/completions`.
  - Full OpenCode & Pi protocol support: `reasoning_content` (`enable_thinking` / `reasoning_effort` / `preserve_thinking`), schema-coerced XML `tool_calls`, `stream_options.include_usage`, `: keepalive` SSE heartbeats during prefill, CORS, chunked transfer encoding up to 32 MiB, and a 3-slot monotonic Prefix KV/GDN cache.

---

## Repository Structure

```text
.
├── build.zig                    # Zig 0.16 build + automatic glslc SPIR-V compilation & embedding
├── build.zig.zon
├── LICENSE                      # MIT
├── scripts/
│   ├── compile_qwen4_ane_se.py      # Compile 40x Shared Expert H13 .anec kernels
│   ├── compile_qwen4_ane_gdn_z.py   # Compile 30x GDN in_proj_z H13 .anec kernels
│   └── compile_qwen4_ane_m7.py      # Compile experimental S=128 sibling ANE banks
├── src/
│   ├── main.zig                 # CLI dispatcher (serve, qwen4-*, inkling-*, ane-*, tok-test, membw)
│   ├── server.zig               # Pure-Zig POSIX HTTP/1.1 + SSE OpenAI server + Prefix KV/GDN cache
│   ├── tokenizer.zig            # Native Qwen4 248K Tiktoken BPE + streaming UTF-8 decoder
│   ├── unicode_tables.zig       # Compact Unicode category tables for BPE pre-tokenization
│   ├── chat_template.zig        # Exact Qwen4 ChatML encoder + thinking/XML tool-call stream parser
│   ├── sampler.zig              # Single-pass BF16 top-K/top-P/min-P + exact MTP rejection sampling
│   ├── safetensors.zig          # Zero-copy mmap safetensors reader
│   ├── weights.zig              # Chunked 512 MiB UMA slab allocator (256-byte BDA aligned)
│   ├── backend/
│   │   ├── vk_ctx.zig           # Vulkan 1.3 BDA + coopmat + indirect dispatch context
│   │   ├── ane_ctx.zig          # Dynamic libane.so Dual-ANE wrapper + hardware telemetry
│   │   └── shaders/             # 64 GLSL 460 compute shaders + common_bda.glsl
│   └── models/
│       ├── qwen4.zig            # Qwen4-35B-A3B trunk + built-in MTP + Dual-ANE S=512 prefill
│       ├── qwen4_ane.zig        # Dual-ANE Shared Expert + GDN-Z bank & persistent Session
│       ├── qwen4_dflash2.zig    # DFlash2 parallel block-8 drafter
│       └── inkling2.zig         # Inkling-2-Mini trunk + 8-token Markov MTP
└── tests/
    ├── parity_mlx.py            # Kernel-level parity gate vs MLX
    ├── verify_qwen4_mlx.py      # End-to-end Qwen4 parity vs MLX
    └── verify_inkling2_mlx.py   # End-to-end Inkling-2-Mini parity vs MLX
```

---

## Prerequisites & Build

### Requirements
- **Hardware:** Apple Silicon (M1/M2 family, tested on M1 Ultra `G13D C0` with 64 GB UMA)
- **OS & Drivers:** Linux (`linux-asahi`) with Mesa/Asahi Vulkan driver supporting `VK_KHR_buffer_device_address` and `VK_KHR_cooperative_matrix` (Borealis ICD recommended)
- **Toolchain:**
  - `zig` `0.16.0`
  - `glslc` (shaderc) with Vulkan 1.3 + SPIR-V 1.6 support
- **Optional (Dual-ANE prefill):** `libane.so` + `mil-hwxc` (set `ANE_LIBANE=/path/to/libane.so`)

### Build

```bash
zig build -Doptimize=ReleaseFast
```

All 64 GLSL compute shaders are compiled automatically by `build.zig` via `glslc --target-env=vulkan1.3 -O` and embedded directly into `./zig-out/bin/nanovk`.

---

## Quick Start

### Environment (Mesa Borealis Vulkan ICD)

```bash
export VK_DRIVER_FILES=/path/to/mesa-borealis-icd/install/share/vulkan/icd.d/asahi_icd.aarch64.json
export AGX_HOIST_ADDR=1
export AGX_SMART_WAITS=1
# Optional for Dual-ANE S=512 prefill:
export ANE_LIBANE=/path/to/libane.so
```

### Run the OpenAI-Compatible Server

```bash
./zig-out/bin/nanovk serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --host 127.0.0.1 \
  --port 8098 \
  --max-ctx 32768 \
  --temp 0.6 \
  --max-tokens 8192 \
  --anec-dir /path/to/se_prefill_s256
```

Test live streaming:

```bash
curl -s http://127.0.0.1:8098/health
curl -sN http://127.0.0.1:8098/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a fast binary search in Zig."}],
    "max_tokens": 512,
    "temperature": 0.6,
    "stream": true
  }'
```

### Compile Dual-ANE Prefill Kernels (Optional, ~0.5 s)

```bash
python3 scripts/compile_qwen4_ane_se.py /path/to/qwen4-35b-a3b-oq4e-mtp /path/to/se_prefill_s256
python3 scripts/compile_qwen4_ane_gdn_z.py /path/to/qwen4-35b-a3b-oq4e-mtp /path/to/se_prefill_s256
```

### Benchmarks & Verification Commands

```bash
# Hardware & memory bandwidth check
./zig-out/bin/nanovk info
./zig-out/bin/nanovk membw 512 20
./zig-out/bin/nanovk ane-info

# Tokenizer & ChatML/XML self-tests (9/9 + 3/3)
./zig-out/bin/nanovk tok-test /path/to/qwen4-35b-a3b-oq4e-mtp

# Qwen4 batched parity (16/16 S=8, 13/13 commitSpec) & per-component kernel timings
./zig-out/bin/nanovk qwen4-batch-test /path/to/qwen4-35b-a3b-oq4e-mtp

# Qwen4 512-token GPU-only vs Dual-ANE prefill benchmark
./zig-out/bin/nanovk qwen4-prefill-bench /path/to/qwen4-35b-a3b-oq4e-mtp /path/to/se_prefill_s256

# Qwen4 512-token plain vs built-in MTP benchmark (NANOVK_WAIT_PLE=1 matches warm server state)
NANOVK_WAIT_PLE=1 ./zig-out/bin/nanovk qwen4-gen /path/to/qwen4-35b-a3b-oq4e-mtp "<token_ids_csv>" 512
NANOVK_WAIT_PLE=1 ./zig-out/bin/nanovk qwen4-mtp /path/to/qwen4-35b-a3b-oq4e-mtp "<token_ids_csv>" 512 1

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
| **`v0.1.1`** | `72c4b37` | GPU candidate compaction (`qwen4_cand_compact.comp`), lazy `resetCache()`, batched SSE + post-`[DONE]` snapshots -> **102.95 tok/s** live `temp=0.6` SSE (`0.325 s` TTFT) |
| **`amd-rdna4`** | `2f5609e`..`6c83b7b` | AMD RDNA 4 / Mesa RADV support: Wave32 `subgroupSizeControl`, multi-slab BDA `HotExpertCache` (Qwen4 & Inkling-2-Mini NVFP4), discrete VRAM Inkling-2-Mini (`256/256` parity), O(1) suffix prompt-lookup -> **121.45 tok/s** SSE edit, **91.83 tok/s** SSE codegen, **1,511.8 tok/s** `S=512` prefill on RX 9060 XT 16 GB |

---

## License

MIT — see [LICENSE](LICENSE).
