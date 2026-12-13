# Architecture and development

[Quick start](../README.md) · [Serving guide](serving.md) · [Benchmarks](benchmarks.md) · [Source tree](#repository-structure) · [History](#milestone-history)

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
    Engine -->|"Intel Xe-LPG UMA"| MTL["Meteor Lake • SIMD16 ALU + FP16 prefill"]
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
6. **Elastic Multi-Slab 64-Bit BDA `HotExpertCache` (`v0.11.0`):** Stores direct 64-bit BDA slot pointers (`U64BufRO`) in a fixed `120 KiB` `HOST_COHERENT` `meta_buf` (`0` = pinned-RAM PCIe fallback), promoting hottest routed experts via batched `vkCmdCopyBuffer` with 2x hysteresis + bounded aging (`97.5–99.5%` VRAM hit rate on 16 GB cards). On desktop GPUs (`WAYLAND_DISPLAY`/`DISPLAY` or `<= 12 GiB`), reserves `1 GiB` compositor headroom (`NANOVK_VRAM_RESERVE_MB`) and allocates `HotExpertCache` in `256.5 MiB` slabs (up to 64 slabs), polling `VK_EXT_memory_budget` (`queryDeviceLocalAvail()`, `< 50 us`) in `server.zig` to shed slabs in `< 2 ms` under VRAM pressure and reclaim them after a 10 s cooldown without invalidating pre-recorded command buffers. On headless servers, uses coarse `<= 3.38 GiB/slab` pools (`< 4 GiB` RADV `maxBufferSize`).
7. **VRAM Budget-Aware Placement & Portable `coopmat` Prefill:** Keeps all non-MoE core weights, scratch, KV, and GDN states in `DEVICE_LOCAL` VRAM, automatically enables full-VRAM mode (`!keep_trunk_moe_in_ram` + VRAM `logits_bf16` + background mmap PLE warmup) on `>= 20 GiB` free-VRAM GPUs, pins Qwen4's 432 MiB MTP routed MoE in VRAM on `>= 6 GiB` free-VRAM GPUs, uses `HOST_CACHED` GTT + `barrierTransferToCompute()` + `amdgpu` TTM stale-budget retry, and routes non-Apple 16×16 `coopmat` GPUs to portable `TILE_T=16` / `BM=128` `*_p.comp` shaders (**7,811.0 tok/s** RTX 5090, **1,641.5 tok/s** RX 9060 XT, **789.1 tok/s** RTX 3070 Ti).
8. **Blackwell `coopmat` Safety, 64B-Aligned Pre-Recorded CBs & Continuous Micro-Batching:** Replaced a non-atomic shared flag and conditional workgroup `barrier()` in `qwen4_attn_flash_p.comp` (`RESCALE_O`) with subgroup-uniform `subgroupOr()` + subgroup-only `memoryBarrierShared(); subgroupBarrier();`, resolving Blackwell (`RTX 5090` SM 120) `Xid 109` faults with full `spirv-val --target-env vulkan1.3` validation. Discrete decode uses dedicated GDDR7-tuned `*_d.comp` shaders (zero-smem 260-WG split-K=8 HC, 4-stream HC up prefetch, software-pipelined `qmm_affine8_d`, warp-parallel `S=2..8` MoE dedup + 2-step prefetch, fused `rmsnorm_gated` in `gdn_delta` gated on `is_discrete`), plus **64-byte-aligned pre-recorded ping/pong Vulkan command buffers** (`step_cbs[2][2][4]` and `multi_cbs[8][4]`, reading dynamic `pos`/`kv_off` from `+0/+64/+128` BDA control slots) eliminating ~1.1–1.4 ms/step of CPU recording overhead (**361.9 tok/s** MTP `gamma=1`, **233.1 tok/s** plain `S=1`, **348.4 tok/s** solo Ollama JSON on RTX 5090; **78.7 tok/s** MTP on RX 9060 XT). For prefill, `qmm_affine8_gemm_p.comp` uses an 8-subgroup `BM=64, BN=64, BK=64` padded tile alongside full-VRAM 1,024-WG `qwen4_gdn_delta_p.comp` (**7,811.0 tok/s** RTX 5090). For concurrent serving, `--max-batch-slots <1..8>` runs a `poll()`-driven continuous micro-batching scheduler (`runBatchedLoop()` + `stepBatchMulti()`) with disjoint per-slot VRAM slabs and immediate `scrubSlot()` + `ZeroingAllocator` wipe (**476–783 agg tok/s** live `B=8` HTTP on RTX 5090; **80.7 agg tok/s** GPU `B=8` on Intel Arc B390).

### Apple Silicon / AGX Engine (`appleFragRc=true`)
9. **Hardware-Exact AGX Hot-Path Preservation, Dual-ANE 370-Handle Split, `C=16` WY GDN & G13D 128-Split `coopmat` FlashDecoding:** Detects Apple G13D on both PCI vendor ID `0x106B` and Mesa `0x10005` (`"Apple"`), routing Apple Silicon to dedicated zero-spill UMA shaders: `frag_rc` direct-register coopmat, 128-bit `uvec4` loads in MoE GEMMs and `qwen4_attn_flash_q8` (`10x AttnFlash(4K)` `96.94 ms`), `<= 16 KiB` 2-WG/core `C=16` Chunkwise WY GatedDeltaNet (`qwen4_gdn_wy_prep_g13d.comp` + `qwen4_gdn_chunk_g13d.comp`, cutting `30x` GDN prefill `-24.4%` to `26.4 ms`), symmetric Dual-ANE column-split `attn_q` + `attn_output_gate` overlapped with FlashAttention plus 50/50 GPU + Dual-ANE `o_proj` with NEON fused `sigmoid(gate)` packing (370 H13J handles total), `uma_cutoff=24` coopmat routing for `25..64`-tok remainders (`-14%` latency at `17.7K`), even-`S` pair-batched shared expert, **`<= 16 KiB` 128-split `16×16×16` GQA-8 `coopmat` FlashDecoding** (`qwen4_attn_sdpa_q8_g13d.comp` + BF16 twin `qwen4_attn_sdpa_g13d.comp`, `2.69x` faster 40K `S=2` attention), and `HOST_CACHED` UMA scratch/logit reads — achieving **82.9 tok/s** plain `S=1`, **110.3 tok/s** BF16 / **106.4 tok/s** Q8 MTP (**512/512 exact**), **112.1 tok/s** Ollama JSON, **171.3 tok/s** SSE edit, **77.81 tok/s** (`17.2K`) / **88.29 tok/s** (`20.5K`) / **64.3–73.6 tok/s** (`40.6K`) Q8_0 long-ctx decode (**76.15 tok/s** @ `25.6K` BF16), **1,062 ms** `40K` 1-turn rewind (**71.5x**), **701.4 tok/s** live `21.1K` cold prefill (`30.09 s`), and **1,088–1,092 tok/s** Dual-ANE `S=512` prefill.

### Intel Xe3 / Mesa ANV Engine (`8x16x16` BF16 XMX + Native `SIMD16`)
10. **Dedicated Xe3 XMX Prefill & Native `SIMD16` Decode:** When `!has_coop_mat_16x16 && has_coop_mat_8x16 && has_coop_mat_bf16`, `nanovk` auto-selects **16 dedicated Xe3 shaders** (`*_xmx.comp` & `*_xmx16.comp`): native `8x16x16` BF16 XMX prefill with `uvec4` ColumnMajor zero-transpose loads, `< 24 KiB` SLM packing, `TILE_T=32` MoE grouping (used for both `S=512` prefill and `S >= 8` verify/multi-batch), chunkwise WY XMX GatedDeltaNet (`C=32`, **2.9x faster** than sequential), GQA-4 shared `Br=16` FlashAttention XMX (`-29%`), overlapped 512-token NVMe PLE prefetch, and spill-free native `SIMD16` decode (`qmm_affine8*`, `*_xmx16` HC/MoE) — hitting **1,021.5 tok/s** `S=512` prefill, **44.1 tok/s** MTP `gamma=2`, **48.6 tok/s** live Ollama JSON, **80.7 agg tok/s** `B=8`, and **92%** of physical LPDDR5x UMA bandwidth (`29.7 ms` `B=1` step).

### Intel Xe-LPG

Qwen4 selects SIMD16 kernels independently of XMX availability. On Meteor Lake, `promptChunkLen` routes 32–512 tokens to the prefill kernels. Short tails use up to 16 tokens per batch. During verification, HyperConnection reductions follow the single-token order and partial commits use the same GatedDeltaNet recurrence as the forward pass. The [benchmarks](benchmarks.md#intel-meteor-lake) show where the precision changes cost time.

Inkling uses SIMD16 for its affine projections and NVFP4 experts. The MXFP8 path retains its 32-lane reductions for both single-token and batched work.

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

## Repository Structure

```text
.
├── build.zig                    # Zig 0.16 build + automatic glslc SPIR-V compilation & embedding
├── build.zig.zon                # Package version and Zig requirement
├── LICENSE                      # MIT
├── docs/                        # Serving, benchmarks, architecture and SVG charts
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
│       ├── qwen4.zig            # Qwen4-35B-A3B trunk + MTP + Q8_0 Split-KV + HotExpertCache + Xe3 XMX + Xe-LPG ALU + Dual-ANE
│       ├── qwen4_ane.zig        # Dual-ANE 6-bank (370-handle) loader & persistent Session
│       ├── qwen4_dflash2.zig    # DFlash2 parallel block-8 drafter
│       ├── inkling2.zig         # Inkling-2-Mini trunk + multi-slab NVFP4 HotExpertCache
│       └── inkling2_mtp.zig     # Inkling-2-Mini 8-token Markov MTP drafter
└── tests/
    ├── parity_mlx.py            # Kernel-level parity gate vs MLX
    ├── verify_qwen4_mlx.py      # End-to-end Qwen4 parity vs MLX
    └── verify_inkling2_mlx.py   # End-to-end Inkling-2-Mini parity vs MLX
```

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
| **M17 (`v0.10.0`)** | `7fc9489` | Intel Meteor Lake SIMD16 acceleration for Qwen4 and Inkling, 32-token prefill threshold, verification fixes and optional adaptive expert tiles. |
| **M18 (`v0.11.0`)** | `v0.11.0` | **Elastic `HotExpertCache` + Compositor VRAM Headroom + Frontpage & 6-GPU Charts Refresh:** added `VkCtx.queryDeviceLocalAvail()` (`VK_EXT_memory_budget`), automatic `1 GiB` Wayland/X11 compositor reserve (`NANOVK_VRAM_RESERVE_MB`) and safe `NANOVK_VRAM_MB` capping in `weights.zig`, live `256.5 MiB`-slab `HotExpertCache` shrink/grow (`< 2 ms` eviction, 10 s grow cooldown, zero pre-recorded CB invalidation) hooked into `server.zig`'s 1 s idle `poll()` & request boundaries, verified live on RTX 3070 Ti 8 GB under 600 MiB pressure spikes; refreshed README frontpage and 6-GPU SVG chart across all 4 vendors / 6 architectures. |
| **`v0.11.1`** | `v0.11.1` | **Hotfix — Qwen4 `ArgmaxPush` 72-Byte Push-Constant ABI Fix:** aligned `ArgmaxPush` in `src/models/qwen4.zig` (`40 B` → `72 B`, adding default-zero `cand_ids_addr`/`cand_vals_addr`/`cand_cnt_addr`/`cand_window`/`cand_cap`) to match `inkling_argmax_softcap.comp` (expanded in `295f4ac`), eliminating out-of-bounds `logits_f32` writes (`RADV GPUVM` write fault on AMD RX 9060 XT / `NVIDIA Xid 109` on RTX 5090, `VkResult = -4`) whenever `write_logits_f32 == true` (`qwen4-prefill-bench` and `--logits-out`), plus a compile-time/unit ABI layout regression test. |
