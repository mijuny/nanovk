# nanovk

**One zero-dependency Zig 0.16 + Pure-Vulkan BDA executable for fast local MoE LLM inference and OpenAI/Ollama serving on Linux — spanning NVIDIA RTX, Apple Silicon (Asahi Linux + Dual-ANE), AMD Radeon RDNA 4, and Intel Arc (Xe3 & Meteor Lake) with no CUDA, no ROCm, no Metal, and no Python runtime.**

[Performance](#performance) · [Why nanovk](#why-nanovk) · [Apple M1 Ultra Progression](#apple-m1-ultra-progression) · [Quick Start](#quick-start) · [Benchmarks](docs/benchmarks.md) · [Architecture](docs/architecture.md) · [Serving Guide](docs/serving.md) · [Releases](https://github.com/mijuny/nanovk/releases)

> **New in v0.11.0:** **Elastic `HotExpertCache` + Compositor VRAM Headroom** for 8–16 GB desktop GPUs. `nanovk` now reserves Wayland/X11 compositor headroom by default and polls live `VK_EXT_memory_budget` VRAM pressure to shed `256 MiB` expert slabs in `< 2 ms` (and reclaim them automatically once VRAM frees up) — keeping Hyprland, browsers, and lockscreens rock-solid without manual VRAM caps. Builds on **v0.10.0**'s native Intel Meteor Lake (Xe-LPG) `SIMD16` + FP16/FP32 ALU acceleration.

---

## Performance

One pure-Vulkan binary running **Qwen4-35B-A3B** (mixed 4/6/8-bit MoE + symmetric `Q8_0` KV) and **Inkling-2-Mini** (NVFP4/MXFP8 MoE) across **all four GPU vendors (6 architectures)**:

![nanovk v0.11.0 Multi-GPU Comparison](docs/images/qwen4_multi_gpu_comparison.svg)

### Qwen4-35B-A3B Across 6 GPUs (tok/s, higher is better)

| GPU (Linux) | Plain `S=1` | Built-in MTP | Live HTTP / SSE Peak | `S=512` Prefill | Long-Context / Batching Highlight |
|---|---:|---:|---:|---:|---|
| **[NVIDIA RTX 5090 32 GB](docs/benchmarks.md#nvidia-rtx-5090)** (Full VRAM) | **233.1** | **361.9** | **348.4** JSON / **314.5** Code | **7,811.0** | **204–253** (`45K`) / **131–137** (`114K`) · **783.3** agg (`B=8`) |
| **[Apple M1 Ultra 64 GB](docs/benchmarks.md#apple-m1-ultra)** (UMA + Dual-ANE) | **82.9** | **110.3** | **171.3** Edit / **112.1** JSON | **1,092.0** (ANE) | **77.8–88.3** (`17–20.5K`) / **73.6** (`40.6K` G13D `coopmat`) |
| **[AMD RX 9060 XT 16 GB](docs/benchmarks.md#amd-radeon-rx-9060-xt)** (RADV Wave32) | **62.9** | **78.7** | **129.4** Edit / **98.4** Code | **1,641.5** | **75.9 / 58.5** (`11.3K` OpenCode) · `98.8%` GDDR6 BW |
| **[NVIDIA RTX 3070 Ti 8 GB](docs/benchmarks.md#nvidia-rtx-3070-ti)** (Elastic VRAM) | **48.5** | **52.8** | **59.4** JSON / **45.8** Edit | **789.1** | Fits 20 GiB MoE + `32K` KV on 8 GB card · **43.5** @ `10.2K` |
| **[Intel Arc B390 23 GB](docs/benchmarks.md#intel-arc-b390)** (Xe3 XMX) | **30.3** | **44.1** | **48.6** JSON / **46.0** `pi` | **1,021.5** | **80.7** agg (`B=8`) · `92%` LPDDR5x BW roofline |
| **[Intel Meteor Lake](docs/benchmarks.md#intel-meteor-lake)** (Xe-LPG `SIMD16`) | **20.5** | **26.8** | **44.7** Edit / **24.1** Code | **168.6** (Q8) | **53.3** agg (`B=8`, `128/128` exact) · no XMX required |

**Inkling-2-Mini (NVFP4/MXFP8 MoE):** **40.8 / 112.1 tok/s** plain / Markov MTP on M1 Ultra (**3.0× / 8.25×** vs `llama.cpp` Vulkan), **36.6 / 42.1 tok/s** on RX 9060 XT, **26.1 / 62.4 tok/s** (`S=1`/`S=8`) on Arc B390, **14.7 / 15.4 tok/s** on Meteor Lake, and **105.3 tok/s** prefill / **21.2 tok/s** live serve on 8.2 GiB hybrid RTX 5090.

**[Full benchmark tables, hardware configs & reproduction commands →](docs/benchmarks.md)**

---

## Why `nanovk`?

- **Single Native Binary, Zero Runtime Dependencies:** Compiles with Zig 0.16 into one self-contained executable embedding **121 GLSL 460 sources (126 compute shader variants)** via `VK_KHR_buffer_device_address` — zero descriptor sets, zero Python, and zero vendor SDK lock-in.
- **Hardware-Native Acceleration Across All 4 GPU Vendors:**
  - **NVIDIA (Blackwell & Ampere):** Tensor Core `VK_KHR_cooperative_matrix`, GDDR7-tuned zero-smem decode kernels, pre-recorded ping/pong command buffers (`1,722 GB/s` = `96.1%` GDDR7 bandwidth on RTX 5090).
  - **Apple Silicon (Asahi Linux + Mesa Borealis):** Direct-register `frag_rc` `coopmat`, `<= 16 KiB` G13D `16×16×16` 128-split `coopmat` FlashDecoding (`2.69×` faster 40K attention), `C=16` Chunkwise WY GatedDeltaNet, and optional **370-handle Dual-ANE** (`libane.so`) prefill offload.
  - **AMD RDNA 4 (Mesa RADV):** Vulkan 1.3 `subgroupSizeControl` Wave32 + WMMA (`316 GB/s` = `98.8%` GDDR6 bandwidth on RX 9060 XT).
  - **Intel Arc Xe3 & Meteor Lake (Mesa ANV):** Native `8×16×16` BF16 XMX + `SIMD16` on Panther Lake, plus zero-spill `SIMD16` + FP16/FP32 ALU prefill on non-XMX Meteor Lake Xe-LPG.
- **Elastic Desktop-Safe VRAM on 8–16 GB GPUs (`v0.11.0`):** Runs 20+ GiB MoE models on 8–16 GB cards via pinned host RAM + multi-slab **`HotExpertCache`**. Automatically reserves compositor headroom and sheds/reclaims `256 MiB` VRAM slabs in `< 2 ms` via live `VK_EXT_memory_budget` — so your Wayland compositor, browsers, and lockscreen never hit VRAM exhaustion.
- **Fast Speculative Decode & Long Context:** 1-submit fused MTP verify+draft, `O(1)` full-context multi-length suffix prompt-lookup (`171.3 tok/s` file edits), zero-copy `mmap` 51B Per-Layer Embeddings, symmetric `Q8_0` KV cache, 128-split GQA FlashDecoding (`137 tok/s` at `114K` ctx on RTX 5090; `73.6 tok/s` at `40.6K` on M1 Ultra), an **8-slot rolling `PrefixCache`**, and a **2-slot pinned-RAM KV Archive** (`12–30 ms` session switching).
- **Production-Ready OpenAI & Ollama Server:** Native Zig HTTP/1.1 server supporting `/v1/chat/completions`, `/v1/completions`, `/api/chat`, `/api/generate`, reasoning/thinking tokens, XML/JSON tool calls (OpenCode & Pi compatible), continuous micro-batching (`--max-batch-slots 1..8`), PCI bus GPU selection (`--gpu`), and stateless zero-retention mode (`--no-prefix-cache` + `ZeroingAllocator` memory scrub).

---

## Apple M1 Ultra Progression

End-to-end pure-Vulkan engineering progression on Apple M1 Ultra (64 GB UMA, Asahi Linux + Mesa Borealis + Dual-ANE) from initial port to `v0.11.0` (**6.07×** MTP and **9.43×** file-edit speedup over `mlx-lm`):

![Qwen4-35B-A3B Decode Throughput on Apple M1 Ultra (Linux)](docs/images/qwen4_decode_throughput.svg)

![Qwen4-35B-A3B 512-Token Prefill Progression on Apple M1 Ultra (Linux)](docs/images/qwen4_prefill_throughput.svg)

---

## Quick Start

### 1. Build & Check Your GPU

Install **Zig 0.16.0**, **`glslc`** (`shaderc`, Vulkan 1.3 + SPIR-V 1.6), Vulkan headers/loader, and a Vulkan 1.3 driver with `VK_KHR_buffer_device_address`. All **121 GLSL sources (126 compute shader variants)** are compiled and embedded automatically into `./zig-out/bin/nanovk`:

```bash
git clone https://github.com/mijuny/nanovk.git
cd nanovk
zig build -Doptimize=ReleaseFast
./zig-out/bin/nanovk info
```

If Vulkan headers or libraries live under `~/.local`, append `--search-prefix "$HOME/.local"`. Run `zig build test -Doptimize=ReleaseFast` for the unit test suite.

### 2. Start the Server

Point `nanovk serve` at a local checkpoint directory containing `config.json`, tokenizer files, and safetensors shards (downloaded separately):

| Model | Tested Checkpoint Layout | Key Capabilities |
|---|---|---|
| **Qwen4-35B-A3B** | `qwen4-35b-a3b-oq4e-mtp` | Mixed 4/6/8-bit MoE, 1-submit MTP, `O(1)` suffix lookup, `Q8_0` 128-split KV, `1..8` batch slots, Dual-ANE |
| **Inkling-2-Mini** | `inkling-2-mini-mlx-4bit` | NVFP4/MXFP8 MoE, 8-token Markov MTP, 6-slot PrefixCache + 2-slot KV Archive, native OpenAI/Ollama serve |

```bash
MODEL_DIR="$HOME/models/qwen4-35b-a3b-oq4e-mtp"
./zig-out/bin/nanovk serve "$MODEL_DIR" \
  --host 127.0.0.1 --port 8098 --model-name local \
  --max-ctx 32768 --kv-q8
```

### 3. Send a Request (OpenAI or Ollama)

```bash
curl -fsS http://127.0.0.1:8098/health
curl -fsSN http://127.0.0.1:8098/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "Write a binary search in Zig."}],
    "max_tokens": 256,
    "stream": true
  }'
```

Point any OpenAI client at `http://127.0.0.1:8098/v1` or any Ollama client at `http://127.0.0.1:8098`.

---

## Documentation

- **[Hardware & Serving Guide](docs/serving.md)** — Discrete GPU elastic VRAM tuning (`NANOVK_VRAM_RESERVE_MB`, `NANOVK_VRAM_MB`, `NANOVK_ELASTIC_CACHE`), Intel Xe3 / Meteor Lake setup, Apple Silicon + Dual-ANE env vars, Inkling-2-Mini serving, and OpenAI/Ollama API examples.
- **[Benchmarks & Verification](docs/benchmarks.md)** — Full per-GPU benchmark tables across all 6 GPUs, kernel breakdowns, and exact reproduction commands.
- **[Architecture & Development](docs/architecture.md)** — Mermaid system & speculative execution diagrams, cross-platform Vulkan kernel insights, source tree map, and milestone history (M0–M18).

## License

MIT — see [LICENSE](LICENSE).
