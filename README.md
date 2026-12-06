# omarchy-nano

Native Zig 0.16 + Borealis Vulkan (`VK_KHR_buffer_device_address`) + Dual-ANE (`libane.so`) inference engine for Apple Silicon running Omarchy Linux.

## Milestone 0 Status (Verified on `hehku` — Apple M1 Ultra `G13D C0`)

- **Toolchain:** Zig 0.16.0 + GLSL 460 (`glslc --target-env=vulkan1.3 -O`) embedded into a single 4.0 MiB binary via `@embedFile`.
- **Zero descriptor sets:** All kernels pass 64-bit GPU pointers directly via `VK_KHR_buffer_device_address` push constants, eliminating Vulkan's 2 GiB `maxStorageBufferRange` cap and per-step descriptor churn.
- **Zero-copy `mmap` safetensors loader:** Verified on `Inkling-2-Mini/mtp.safetensors` (54 tensors, 606.34 MiB).
- **Sustained DRAM Bandwidth (`512 MiB x 20`, exceeding M1 Ultra SLC):** **719.1 GB/s peak / 709.0 GB/s mean** (89.9% of M1 Ultra's 800 GB/s theoretical ceiling).
- **Numerical Parity vs `omarchy-mlx` (`f3849004`):**
  - `rms_norm` (4x2304, bf16): `max_abs = 0.000000`, `cos = 0.99999988`
  - `qmm_affine4` g=32 (2x1024x2048): `max_abs = 0.000000`, `cos = 1.00000000`
  - `qmm_affine4` g=64 (2x1024x2048): `max_abs = 0.000000`, `cos = 1.00000000`
  - `qmm_nvfp4` g=16 (2x2304x2304, global_scale=0.375): `max_abs = 0.007812`, `cos = 0.99999589`

## Build & Verify

```bash
zig build -Doptimize=ReleaseFast

export VK_ICD_FILENAMES=/home/mikko/src/mesa-borealis-icd/install/share/vulkan/icd.d/asahi_icd.aarch64.json
export AGX_HOIST_ADDR=1
export AGX_SMART_WAITS=1

./zig-out/bin/omarchy-nano info
./zig-out/bin/omarchy-nano membw 512 20
./zig-out/bin/omarchy-nano inspect /home/mikko/models/inkling-2-mini-mlx-4bit/mtp.safetensors
~/.venvs/mlx-qwen4/bin/python tests/parity_mlx.py ./zig-out/bin/omarchy-nano
```
