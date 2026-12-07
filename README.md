# nanovk

**Zero-dependency Zig 0.16 + Vulkan BDA (`VK_KHR_buffer_device_address`) + Dual-ANE (`libane.so`) local LLM inference engine and OpenAI/SSE server built from scratch for Apple Silicon on Linux.**

`nanovk` compiles into a single self-contained native binary with **74 embedded GLSL 460 compute shaders**, zero Vulkan descriptor sets, hardware `VK_KHR_cooperative_matrix` (`simd_matrix_fmadd32`) on Apple G13D (Mesa/Asahi Borealis), asymmetric concurrent Dual-ANE (`accel0` + `accel1`, 320 H13J handles) prefill offload, symmetric **Q8_0 KV cache** (`96K` context in `1.05 GiB`), and a native Zig OpenAI-compatible HTTP/SSE server (Tiktoken BPE tokenizer, ChatML/thinking/XML tool-calling, prefix KV+GDN caching, GPU top-K candidate compaction, 1-submit fused speculative MTP verify+draft, O(1) hash-chained multi-length suffix prompt-lookup across the full 96K context, and exact rejection sampling) with zero Python runtime dependencies.

---

## Headline Benchmarks (Apple M1 Ultra `G13D C0`, 64 GB UMA, Omarchy Linux)

All throughput numbers were measured end-to-end on Linux (`linux-asahi`, Mesa Borealis Vulkan ICD, `AGX_HOIST_ADDR=1 AGX_SMART_WAITS=1`) with **100% bit-exact greedy parity** verified between plain decode (`S=1`) and speculative MTP / hybrid suffix-lookup decode (`GEN == MTP`) in both BF16 KV and Q8_0 KV modes.

| Model & Workload | `nanovk` v0.4.0 | Baseline Comparison | Speedup | Parity / Accuracy |
|---|---:|---|---:|---|
| **Qwen4-35B-A3B** Live SSE File Edit (`temp=0.0`/`0.6`, 96K Q8 KV) | **155.4 / 155.0 tok/s** (`6.44 ms/tok`) | `mlx-lm` Qwen4 MTP (`18.17 tok/s`) | **8.55x** | `93.8%` spec accept (`ng=347/36`), lossless rejection |
| **Qwen4-35B-A3B** Live SSE Long-Distance File Edit (`8,329` ctx, Q8 KV) | **125.96 tok/s** (`7.94 ms/tok`) | `v0.3.0` 4K window (missed) | **~1.20x** | `98.4%` spec accept (`ng=369/35`, ~7.8K tokens back) |
| **Qwen4-35B-A3B** Live SSE Direct Code & Tool Calls (`temp=0.6`, 96K Q8 KV) | **109.2–109.8 tok/s** (`0.28 s` TTFT) | `v0.1.0` server (`66–72 tok/s`) | **1.55x–1.65x** | Exact `read_file` XML tool call |
| **Qwen4-35B-A3B** CLI Hybrid MTP + Suffix Lookup (Code, 512 tok, Q8/BF16) | **104.1–111.8 tok/s** | `mlx-lm` Qwen4 MTP (`18.17 tok/s`) | **5.73x–6.15x** | **512/512 exact** (`GEN == MTP` in Q8 & BF16) |
| **Qwen4-35B-A3B** CLI DFlash2 Block-8 Drafter (`p_min=0.85, max_d=2`) | **87.75 tok/s** (`2.22 tok/rd`) | M4 initial DFlash2 (`68.49 tok/s`) | **1.28x** | `512/512` exact (`max_d=7`), `sel=0.093 ms/rd` |
| **Qwen4-35B-A3B** Plain `S=1` Decode (512 tok) | **80.50 tok/s** (`12.02–12.53 ms` step) | M2 initial Vulkan (`60.94 tok/s`) | **1.32x** | 16/16 `S=8`, 13/13 `commitSpec` (BF16 & Q8 KV) |
| **Qwen4-35B-A3B** Asymmetric Dual-ANE + GPU `S=512` Prefill | **1,004.2 tok/s** (`509.85 ms`) | GPU `S=16` (`192.8 tok/s`) / `v0.2.0` (`898.7`) | **5.21x / 1.12x** | `next_tok=271` (Q8 KV: `999.8 tok/s`, `next_tok=271`) |
| **Qwen4-35B-A3B** Live 4K / 18K HTTP Prefill (`96K` Q8 KV + Dual-ANE) | **860.7 / 589.8 eff. tok/s** | `v0.2.0` 4K (`773.4 eff. tok/s`) | **1.11x** | Exact needle retrieval at `18,285` ctx (`35.5 GiB` RSS) |
| **Qwen4-35B-A3B** Cold Load (`96K` Q8 KV + MTP + 320 ANE, mmap PLE) | **8.68 s** (`1.05 GiB` KV @ 96K) | `mlx-lm` (`~27 s`, `31.49 GiB`) | **~3.1x faster** | 3x context window vs 32K BF16 at same `35.5 GiB` RSS |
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

### Qwen4-35B-A3B Decode Throughput (tok/s)

![Qwen4-35B-A3B Decode Throughput on Apple M1 Ultra (Linux)](docs/images/qwen4_decode_throughput.svg)

### Qwen4-35B-A3B 512-Token Prefill Throughput (tok/s)

![Qwen4-35B-A3B 512-Token Prefill Progression on Apple M1 Ultra (Linux)](docs/images/qwen4_prefill_throughput.svg)

### Live OpenAI/SSE Server Benchmarks (`v0.1.0` -> `v0.3.0` -> `v0.4.0`, `--max-ctx 98304 --kv-q8`)

In `v0.4.0` (M10), adding **symmetric Q8_0 KV caching** (`1,072.5 MiB` for `98,304` tokens = 3x context at the same `35.5 GiB` RSS), **33-WG weight-sharing `S>=4` Hyper-Connections** (`S=8` down `50.37 -> 47.43 ms`, `S=16` down `88 -> 83.3 ms`), **zero-barrier vectorized `rmsnorm_gated`**, and an **O(1) hash-chained multi-length suffix prompt-lookup index** (`K=4..11` across the entire 96K context) jumped live file edits to **155.4 tok/s** and 8.3K long-distance edits to **126.0 tok/s**:

| Live HTTP/SSE Workload (`:8098`) | `v0.1.0` (`32K` BF16) | `v0.3.0` (`32K` BF16) | `v0.4.0` (`96K` Q8_0 KV) | Notes |
|---|---:|---:|---:|---|
| Direct code (`temp=0.6`, 384 tok, SSE) | 67.9 tok/s (`0.65 s`) | 106.73 tok/s (`0.287 s`) | **109.81 tok/s** (`0.282 s` TTFT) | `109.52 tok/s` client SSE |
| Direct code (`temp=0.0`, 384 tok, SSE) | ~88–92 tok/s (`0.65 s`) | 102.96 tok/s (`0.292 s`) | **102.93 tok/s** (`0.289 s` TTFT) | `102.56 tok/s` client SSE |
| Tool call (`temp=0.6`, `prompt=175`, SSE) | 71.9 tok/s (`1.64 s`) | 107.61 tok/s | **109.19 tok/s** | Exact `read_file` `{"path":"/etc/hostname"}` |
| File edit (`temp=0.0` / `0.6`, 420 tok, SSE) | — | 118.17 / 117.69 tok/s | **155.38 / 154.96 tok/s** | **+31.5%** over `v0.3.0` (`ng=347/36`, `93.8%` accept) |
| Long-distance file edit (`prompt=8,329`, SSE) | — | — (missed 4K cap) | **125.96 tok/s** (`746.0 pf/s`) | Full-context suffix lookup (~7.8K back, `98.4%` accept) |
| Long context (`prompt=18,285`, 96K Q8 KV) | — | — | **589.8 eff. tok/s** (`31.0 s` TTFT) | Exact retrieval across 18.3K tokens (`35.5 GiB` RSS) |

---

## System Architecture

```mermaid
flowchart LR
    Client["OpenAI / OpenCode / Pi Client"] -->|"HTTP/1.1 + SSE"| Server["server.zig\nAll-Zig HTTP + SSE + Prefix KV/GDN Cache"]
    Server --> Tok["tokenizer.zig + chat_template.zig\n248K Tiktoken BPE + ChatML + XML Tools"]
    Server --> Lookup["prompt_lookup.zig + sampler.zig\nO(1) 96K Multi-Length Suffix Lookup + Exact Rejection"]
    Tok --> Engine["models/qwen4.zig & inkling2.zig\nPure-BDA Graph + O(1) Ping-Pong GDN + 96K Q8_0 KV"]
    Lookup --> Engine

    Engine -->|"VK_KHR_buffer_device_address\nZero Descriptor Sets"| GPU["Apple G13D 64-Core GPU\n74 Embedded GLSL 460 + coopmat Shaders"]
    Engine -->|"submitAsync() + Persistent Session\n320 Live H13J .anec Handles (5 Banks)"| ANE["Dual Apple Neural Engines\n/dev/accel/accel0 + accel1 (libane.so)"]
    Engine -->|"Zero-Copy mmap + MADV_HUGEPAGE\nBackground MADV_POPULATE_READ"| PLE["51B-Param Per-Layer Embeddings\n128 Shards (No GPU Heap Copy)"]

    GPU --- UMA[("64 GB Unified Memory\n512 MiB BDA Slabs · 719 GB/s")]
    ANE --- UMA
    PLE --- UMA
```

### 1-Submit Fused MTP Verify+Draft & O(1) Multi-Length Suffix Lookup (M8–M10)

Instead of snapshotting 60 MiB of GatedDeltaNet recurrent states every speculative round or issuing two back-to-back Vulkan submits (`verify` then `draft`) on every accepted round, `nanovk` combines a double-buffered GDN state slab (`2 x 60 MiB`) with **single-submit speculative verify+draft (`stepVerifyAndDraft()`)** and **last-token-only (`S=1`) MTP layer execution**. Outside `<think>` blocks, `PromptLookupIndex` maintains a 4-gram hash chain over the entire 96K context (`< 2 us` per step), extends matches backwards up to 32 tokens to choose the **longest suffix match**, and dynamically drafts `K=4..11` tokens verified in one `stepBatch(S=K+1)` call with exact lossless rejection sampling (`sampleExcluding()`):

```mermaid
sequenceDiagram
    participant CPU as CPU Coordinator
    participant GPU as Apple G13D GPU
    participant GDN as GDN Ping-Pong State (A / B)

    alt Outside reasoning & longest-suffix match found across 96K history (K=4..11)
        CPU->>GPU: Single Submit: Verify [anchor, d1..dK] (S=K+1, fast 33-WG HC) + Exact Rejection
        CPU->>GPU: 1x mtpCommitAndDraft (last-token-only MTP tail) -> next_draft
    else Default 1-Submit Fused MTP (gamma=1)
        CPU->>GPU: Single Submit: Verify [anchor, draft] (S=2) + Speculative MTP Draft (~17.50 ms)
        GPU->>GDN: Read active half A -> compute t=0, t=1 -> write post-S state to alt half B
        GPU->>GPU: LM Head + Argmax/Compact + GPU prep [draft, v1] -> S=1 MTP Draft Tail (slot 4)
        GPU-->>CPU: Verified tokens [v0, v1] + pre-computed next_draft
        alt Draft accepted & sampled tok2 == v1 (~88-99% of rounds)
            CPU->>GDN: Flip 1 bit (active = B) & adopt next_draft — 0.000 ms, 0 extra submits!
        else Rejected or temp>0 diverged tok2
            CPU->>GPU: Fallback Submit: commitSpec(A -> A, keep=1) / exact MTP draft
        end
    end
```

---

## Detailed Kernel Breakdown

### Qwen4-35B-A3B Decode Latency Breakdown (`qwen4-batch-test`, 40 layers, `v0.4.0` Q8_0 KV)

| Component | `S=1` Decode | `S=2` MTP Verify | `S=3` MTP Verify | `S=8` Batched | Key Shaders & Optimization |
|---|---:|---:|---:|---:|---|
| `81x` Hyper-Connections | 3.38 ms | **3.56 ms** | **4.96 ms** | **7.55 ms** | `qwen4_hc_norm_down` (`S=1,2`), 33-WG `qwen4_hc_norm_down_s2` (`S>=4` even: **-2.6 ms** on `S=8`!), `qwen4_hc_up_s2`/`s3` |
| `30x` GatedDeltaNet | 3.37 ms | **4.26 ms** | **5.52 ms** | 13.38 ms | `qmm_affine8_s2`/`s3`, `qwen4_gdn_conv`, 32-lane `qwen4_gdn_delta`, zero-barrier `uvec2` `qwen4_rmsnorm_gated` |
| `10x` FullAttention | 1.10 / 1.67 ms | **1.33 / 1.61 ms** | **1.62 / 1.67 ms** | 3.56 / 3.64 ms | BF16 / Q8_0 (`qwen4_attn_qk_rope_q8`, vectorized `uvec2` `qwen4_attn_sdpa_q8`) |
| `40x` MoE + Shared Expert | 3.78 ms | **5.48 ms** | **7.14 ms** | 16.57 ms | `qwen4_moe_router` (`S=2`/`S=3` weight-sharing + 1-sg top-8), `qwen4_sh_gate_up_s2`/`s3`, `qwen4_moe_down_fused` |
| `1x` 6-bit LM Head (`248,320 x 2048`) | **1.18 ms** | **1.66 ms** | **2.15 ms** | 4.18 ms | Pure `S=1` 6 KB `qmm_affine6_s12`; dedicated low-register `qmm_affine6_s2` & `qmm_affine6_s3` |
| `1x` Argmax | 0.29 ms | 0.29 ms | 0.29 ms | 0.27 ms | 2-stage 64-WG `uvec4` `qwen4_argmax_fast` (~0.04 ms in-batch) |
| **Full 40-Layer Total (incl. commit)** | **12.02–12.81 ms** | **15.73 ms** (`7.86 ms/tok`) | **21.00–21.29 ms** (`7.00 ms/tok`) | **47.43 ms** (`5.93 ms/tok`) | **`S=16`: `83.31 ms` (`5.21 ms/tok`)** |

### Qwen4-35B-A3B `S=512` Prefill Component Breakdown (GPU-only vs Asymmetric Dual-ANE)

| Component (`S=512`, 40 layers) | M3b Baseline | M5 `coopmat` | M8 (`v0.2.0`) | M9/M10 (`v0.4.0`) | Notes |
|---|---:|---:|---:|---:|---|
| `80x` HC (`norm + down + inj + up`) | ~320 ms | 85.1 ms | 82.43 ms | **82.59 ms** | Native FP16 dequant `qmm_affine8_gemm` + `sW`-staged `qwen4_hc_up_gemm`; `mlp_hc[0..255]` overlapped with Dual-ANE `gdn_out` |
| `30x` GDN (`qkv + z + conv + delta + out`) | ~550 ms | 210.0 ms | 201.06 ms | **200.60 ms** | Dual-ANE `gdn_z` + `gdn_out` + asymmetric `accel1` `gdn_qkv[384..511]` concurrently with GPU |
| `10x` FullAttention | 142.30 ms | 61.5 ms | 59.71 ms | **57.05 / 58.39 ms** | Zero-spill Q-resident FlashAttention-2 (BF16 / Q8_0 `qwen4_attn_flash_q8`) + `accel1` `attn_q[384..511]` |
| `40x` MoE Router | — | 17.5 ms | 11.21 ms | **11.34 ms** | `qwen4_moe_router_gemm` (`coopmat` BF16->FP16) |
| `40x` Routed MoE (`grp + gate_up + down`) | 806.68 ms | 292.5 ms | 200.34 ms | **173.67 ms** | Double-buffered power-of-2 `sX[2][64*16]` halving barriers (`116.39 + 57.28 ms`, **-26.7 ms**) |
| `40x` Shared Expert | — | 28.0 ms | 26.74 ms | **26.80 ms** | Offloaded to Dual-ANE concurrently with Routed MoE |
| **Total GPU-only `S=512`** | 2151.64 ms (238 tok/s) | 738.86 ms (693 tok/s) | 608.54 ms (841.4 tok/s) | **594.80 ms (860.8 tok/s)** | Q8_0 KV: `595.66 ms` (`859.6 tok/s`), `next_tok=271` |
| **Total GPU + Dual-ANE `S=512`** | 1828.31 ms (280 tok/s) | 691.11 ms (741 tok/s) | 569.71 ms (898.7 tok/s) | **509.85 ms (1,004.2 tok/s)** | Q8_0 KV: `512.11 ms` (`999.8 tok/s`), 320 H13J handles |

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
2. **Static Register & Shared-Memory Occupancy Thresholds on Apple G13D (AGX):** AGX allocates registers statically for the heaviest branch in a shader and drops occupancy across 8 KB / 16 KB shared-memory boundaries. Routing `S=1,2` to 65-WG `16 KB` `hc_norm_down` (all 64 cores active at `3 WGs/core`) and `S>=4` even to 33-WG `256`-thread weight-sharing `hc_norm_down_s2` cut `S=8` from `50.37 -> 47.43 ms` and `S=16` from `88 -> 83.3 ms`.
3. **Zero-Multiply Symmetric Q8_0 KV Cache:** Quantizing K and V per `(head, pos)` to signed `int8[-127, 127]` (`256 B/pos`) + `f32` scale (`4 B/pos`) halves KV memory (`1.05 GiB` at `96K` ctx across all 11 FullAttention + MTP layers). In `qwen4_attn_sdpa_q8.comp`, `uvec2` (8 int8/lane) loads with hardware `bitfieldExtract` multiply by `k_scale` ONCE after `subgroupAdd` and fold `v_scale` into `beta` — zero per-element dequant multiplies.
4. **O(1) Full-Context Suffix Lookup vs 5-Layer DFlash2 on 256-Expert MoE:** On Qwen4-35B-A3B, verifying `S=3..8` activates ~2.5x–6x as many routed experts as `S=1`. Benchmarking our upgraded 5-layer DFlash2 drafter (`87.75 tok/s` at `2.22 tok/rd`, `6.08 ms/rd` draft) proved that **1-submit fused MTP `gamma=1`** (`106–110 tok/s`) paired with **O(1) full-context multi-length suffix lookup** (`0.00 ms` draft, `K=4..11`, **126–155.4 tok/s** on edits) decisively wins on 256-expert MoE models.
5. **Asymmetric Dual-ANE Scheduling:** Chaining `accel1` (`gdn_z[256..511]` + `gdn_qkv[384..511]`, `attn_q[384..511]`) while `accel0` runs `gdn_z[0..255]` and overlapping GPU `mlp_hc[0..255]` behind Dual-ANE `gdn_out[256..511]` balances both dies (`118 ms` vs `107 ms`) and crosses **1,004.2 tok/s** on `S=512` prefill.
6. **Zero-Copy mmap PLE + Non-Blocking Warmup:** Qwen4's 51B-parameter Per-Layer Embeddings stay zero-copy `mmap`'d across 128 safetensors shards (`MADV_HUGEPAGE`), cutting GPU heap usage from `31.49 GiB` to `20.04 GiB`.

---

## Supported Models & Features

- **Qwen4-35B-A3B (`qwen4-35b-a3b-oq4e-mtp`):**
  - 40 layers: 30x GatedDeltaNet + 10x FullAttention, 256 routed experts (top-8, affine4 `g=64`), shared expert (affine8 `g=128`), 81x Hyper-Connections (affine8 `g=64`), 6-bit affine `lm_head [248320, 2048]`, Layer-1 51B-parameter Per-Layer Embeddings.
  - Symmetric **Q8_0 KV cache** (`--kv-q8` / `NANOVK_KV_Q8=1`) enabling `64K–96K+` context windows in 64 GB UMA (`1.05 GiB` at `98,304` ctx).
  - Built-in 1-layer FullAttention+MoE MTP speculative decoding (`gamma=1` 1-submit fused, `gamma=2`, and O(1) full-context multi-length suffix prompt-lookup `K=4..11`, with greedy & exact Leviathan/Chen rejection sampling).
  - Optional DFlash2 parallel block-8 drafter (`qwen4_dflash2.zig`) with parallel 5-layer K/V injection, codebook prefetch, and adaptive `p_min` truncation (**87.75 tok/s**, **512/512 exact parity**).
  - Optional Asymmetric Dual-ANE prefill offload (`--anec-dir`) across 5 projection banks (`SE`, `gdn_z`, `gdn_out`, `gdn_qkv`, `attn_q` — 320 H13J handles, opt-out via `NANOVK_ANE_NO_EXTRA=1`).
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
│   └── compile_qwen4_ane_m7.py      # Compile sibling gdn_out / gdn_qkv / attn_q ANE banks
├── src/
│   ├── main.zig                 # CLI dispatcher (serve, qwen4-*, inkling-*, ane-*, tok-test, membw)
│   ├── server.zig               # Pure-Zig POSIX HTTP/1.1 + SSE OpenAI server + Prefix KV/GDN cache
│   ├── prompt_lookup.zig        # O(1) hash-chained multi-length suffix prompt-lookup index (96K+ ctx)
│   ├── tokenizer.zig            # Native Qwen4 248K Tiktoken BPE + streaming UTF-8 decoder
│   ├── unicode_tables.zig       # Compact Unicode category tables for BPE pre-tokenization
│   ├── chat_template.zig        # Exact Qwen4 ChatML encoder + thinking/XML tool-call stream parser
│   ├── sampler.zig              # Single-pass BF16 top-K/top-P/min-P + exact MTP & suffix rejection sampling
│   ├── safetensors.zig          # Zero-copy mmap safetensors reader
│   ├── weights.zig              # Chunked 512 MiB UMA slab allocator (256-byte BDA aligned)
│   ├── backend/
│   │   ├── vk_ctx.zig           # Vulkan 1.3 BDA + coopmat + indirect dispatch context
│   │   ├── ane_ctx.zig          # Dynamic libane.so Dual-ANE wrapper + hardware telemetry
│   │   └── shaders/             # 74 GLSL 460 compute shaders + common_bda.glsl
│   └── models/
│       ├── qwen4.zig            # Qwen4-35B-A3B trunk + built-in MTP + Q8_0 KV + Dual-ANE S=512 prefill
│       ├── qwen4_ane.zig        # Dual-ANE 5-bank (320-handle) loader & persistent Session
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

All 74 GLSL compute shaders are compiled automatically by `build.zig` via `glslc --target-env=vulkan1.3 -O` and embedded directly into `./zig-out/bin/nanovk`.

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

### Run the OpenAI-Compatible Server (`96K` Q8_0 KV Cache)

```bash
./zig-out/bin/nanovk serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --host 127.0.0.1 \
  --port 8098 \
  --max-ctx 98304 \
  --kv-q8 \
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

### Compile Dual-ANE Prefill Kernels (Optional, ~1 s)

```bash
python3 scripts/compile_qwen4_ane_se.py /path/to/qwen4-35b-a3b-oq4e-mtp /path/to/se_prefill_s256
python3 scripts/compile_qwen4_ane_gdn_z.py /path/to/qwen4-35b-a3b-oq4e-mtp /path/to/se_prefill_s256
python3 scripts/compile_qwen4_ane_m7.py /path/to/qwen4-35b-a3b-oq4e-mtp /path/to/se_prefill_s256
```

### Benchmarks & Verification Commands

```bash
# Hardware & memory bandwidth check
./zig-out/bin/nanovk info
./zig-out/bin/nanovk membw 512 20
./zig-out/bin/nanovk ane-info

# Unit tests + Tokenizer & ChatML/XML self-tests
zig build test
./zig-out/bin/nanovk tok-test /path/to/qwen4-35b-a3b-oq4e-mtp

# Qwen4 batched parity (16/16 S=8, 13/13 commitSpec) & per-component timings (add NANOVK_KV_Q8=1 for Q8 KV)
./zig-out/bin/nanovk qwen4-batch-test /path/to/qwen4-35b-a3b-oq4e-mtp

# Qwen4 512-token GPU-only vs Dual-ANE prefill benchmark
./zig-out/bin/nanovk qwen4-prefill-bench /path/to/qwen4-35b-a3b-oq4e-mtp /path/to/se_prefill_s256

# Qwen4 512-token plain vs built-in MTP / hybrid suffix lookup / DFlash2 benchmarks
NANOVK_WAIT_PLE=1 ./zig-out/bin/nanovk qwen4-gen /path/to/qwen4-35b-a3b-oq4e-mtp "<token_ids_csv>" 512
NANOVK_WAIT_PLE=1 ./zig-out/bin/nanovk qwen4-mtp /path/to/qwen4-35b-a3b-oq4e-mtp "<token_ids_csv>" 512 0
NANOVK_WAIT_PLE=1 ./zig-out/bin/nanovk qwen4-dflash2 /path/to/qwen4-35b-a3b-oq4e-mtp /path/to/qwen4-35b-a3b-dflash2 "<token_ids_csv>" 512 0.85 2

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
| **`nvidia-discrete`** | `3e8c924` | Unified discrete GPU VRAM/PCIe backend, portable `VK_KHR_cooperative_matrix` prefill (**727.6 tok/s** on RTX 3070 Ti 8 GB), GQA 8-Head Shared Split-KV SDPA (**+31.4%** 21K decode on M1 Ultra), 2-slot pinned-RAM KV archive (**13.5 ms** 21K restore on M1 Ultra, **29.6 ms** 10K restore on RTX 3070 Ti) |
| **`amd-rdna4`** | `2f5609e`..`6c83b7b` | AMD RDNA 4 / Mesa RADV support: Wave32 `subgroupSizeControl`, multi-slab BDA `HotExpertCache` (Qwen4 & Inkling-2-Mini NVFP4), discrete VRAM Inkling-2-Mini (`256/256` parity), O(1) suffix prompt-lookup -> **121.45 tok/s** SSE edit, **91.83 tok/s** SSE codegen, **1,511.8 tok/s** `S=512` prefill on RX 9060 XT 16 GB |

---

## License

MIT — see [LICENSE](LICENSE).
