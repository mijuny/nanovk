# omarchy-nano

Native Zig 0.16 + Borealis Vulkan (`VK_KHR_buffer_device_address`) + Dual-ANE (`libane.so`) inference engine for Apple Silicon running Omarchy Linux.

## Verified Results on `hehku` (Apple M1 Ultra `G13D C0`, 64 GB)

### Milestone 0 — Pure-BDA Vulkan Compute & Parity Gate
- **Binary:** Single Zig 0.16 binary with 41 GLSL 460 + BDA compute shaders compiled via `glslc --target-env=vulkan1.3 -O` and embedded via `@embedFile`.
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

## Build & Verify

```bash
zig build -Doptimize=ReleaseFast

export VK_DRIVER_FILES=/home/mikko/src/mesa-borealis-icd/build/src/asahi/vulkan/asahi_icd.aarch64.json
export AGX_HOIST_ADDR=1
export AGX_SMART_WAITS=1

./zig-out/bin/omarchy-nano info
./zig-out/bin/omarchy-nano membw 512 20
~/.venvs/mlx-qwen4/bin/python tests/parity_mlx.py ./zig-out/bin/omarchy-nano
~/.venvs/mlx-qwen4/bin/python tests/verify_inkling2_mlx.py
./zig-out/bin/omarchy-nano qwen4-batch-test /home/mikko/models/qwen4-35b-a3b-oq4e-mtp
```
