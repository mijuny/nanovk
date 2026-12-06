# omarchy-nano

Native Zig 0.16 + Borealis Vulkan (`VK_KHR_buffer_device_address`) + Dual-ANE (`libane.so`) inference engine for Apple Silicon running Omarchy Linux.

## Verified Results on `hehku` (Apple M1 Ultra `G13D C0`, 64 GB)

### Milestone 0 — Pure-BDA Vulkan Compute & Parity Gate
- **Binary:** Single 4.5 MiB Zig 0.16 binary with 15 GLSL 460 + BDA compute shaders compiled via `glslc --target-env=vulkan1.3 -O` and embedded via `@embedFile`.
- **Zero descriptor sets:** All kernels pass 64-bit GPU pointers directly via `VK_KHR_buffer_device_address` push constants, eliminating Vulkan's 2 GiB `maxStorageBufferRange` cap and per-step descriptor churn.
- **Sustained DRAM Bandwidth (`512 MiB x 20`, exceeding M1 Ultra SLC):** **719.1 GB/s peak / 709.0 GB/s mean** (89.9% of M1 Ultra's 800 GB/s theoretical ceiling).
- **Kernel Parity vs `omarchy-mlx` (`f3849004`):** `rms_norm` (`max_abs=0.000000`), `qmm_affine4` g=32 & g=64 (`max_abs=0.000000`, `cos=1.00000000`), `qmm_nvfp4` g=16 (`max_abs=0.007812`, `cos=0.99999589`).

### Milestone 1a — Inkling 2 Mini End-to-End (Plain Decode, 48 Looped Visits)
- **Model:** `Inkling-2-Mini-4bit` (24 physical layers, 3x looped 12-layer core = 48 visits/token, 128 routed experts top-8, NVFP4 layers 0-22 + MXFP8 layer 23, affine4 attention/embed/lm_head, sliding + full relative attention with sinks, depth attention residuals, message gates, static + dynamic short convolutions).
- **Load time:** **5.04 s** (1,137 text tensors, 15.53 GiB across 48 chunked 512 MiB UMA slabs, vision tower skipped).
- **Throughput (plain decode, single-submit command buffer, no MTP yet):**
  - 64-token decode: **40.79 tok/s** (`24.51 ms/tok`), prefill **44.3 tok/s**
  - 256-token decode: **39.54 tok/s** (`25.29 ms/tok`) via 8-subgroup Split-K FlashDecoding
  - Comparison on `hehku`: **3.00x** faster than `llama.cpp` Vulkan (`13.58 tok/s`) and **+20.4%** faster than `omarchy-mlx` `bench_decode` (`33.88 tok/s`).
- **Full-Model Parity vs `omarchy-mlx` (`f3849004`):**
  - Logits cosine: **0.99995589**, identical top-5 tokens
  - Greedy generation: **64 / 64 exact token-ID match**

## Build & Verify

```bash
zig build -Doptimize=ReleaseFast

export VK_ICD_FILENAMES=/home/mikko/src/mesa-borealis-icd/install/share/vulkan/icd.d/asahi_icd.aarch64.json
export AGX_HOIST_ADDR=1
export AGX_SMART_WAITS=1

./zig-out/bin/omarchy-nano info
./zig-out/bin/omarchy-nano membw 512 20
~/.venvs/mlx-qwen4/bin/python tests/parity_mlx.py ./zig-out/bin/omarchy-nano
~/.venvs/mlx-qwen4/bin/python tests/verify_inkling2_mlx.py
```
