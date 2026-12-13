# Hardware and serving guide

[Quick start](../README.md#quick-start) · [API examples](#api-examples) · [Benchmarks](benchmarks.md) · [Architecture](architecture.md)

## Hardware and memory

Start with a short context and a single request. Increase `--max-ctx` or the number of Qwen4 slots after checking the memory reported at startup. `./zig-out/bin/nanovk info` shows the selected GPU, available heap and Vulkan capabilities.

The local Qwen4 checkpoint occupies about 33 GiB on disk. A run with MTP loaded 20.03 GiB of weights and memory-mapped the per-layer embeddings separately. Inkling loaded 15.53 GiB of text tensors. Leave room for the KV cache, scratch buffers, the desktop and other applications. On integrated GPUs, CPU and GPU allocations share system memory.

### Tested platforms

- **Apple Silicon** (M1/M2 family on `linux-asahi` + Mesa/Asahi Borealis Vulkan ICD; optional `libane.so` Dual-ANE)
- **AMD RDNA 3/4** (tested on Radeon RX 9060 XT 16 GB with Mesa RADV 26.2+, Vulkan 1.3 `subgroupSizeControl` + `VK_KHR_cooperative_matrix`)
- **NVIDIA RTX** (tested on GeForce RTX 5090 32 GB Blackwell and RTX 3070 Ti 8 GB Ampere with NVIDIA Vulkan 1.3 driver + `VK_KHR_cooperative_matrix`)
- **Intel Arc Xe3** (tested on Arc B390 Panther Lake iGPU with Mesa ANV 26.2+, Vulkan 1.3 `subgroupSizeControl` + `VK_KHR_cooperative_matrix` `8x16x16` + `VK_KHR_shader_bfloat16`)
- **Intel Arc Xe-LPG** (tested on Core Ultra 7 165H Meteor Lake with Mesa ANV, SIMD16 and FP16 arithmetic)

### Build

Install the Vulkan loader, Vulkan headers, a suitable driver, Zig 0.16.0 and `glslc` with Vulkan 1.3 and SPIR-V 1.6 support.

```bash
zig build test -Doptimize=ReleaseFast
zig build -Doptimize=ReleaseFast
```

The **121 GLSL sources** are compiled into **126 compute shader variants** by `build.zig` via `glslc --target-env=vulkan1.3 -O` and embedded directly into `./zig-out/bin/nanovk`.

For a local Vulkan installation, append `--search-prefix "$HOME/.local"` to both Zig commands. If `nanovk info` fails, check that the driver and its Vulkan ICD are available to the process.

## Model directories

Point `serve` at the directory containing `config.json`, the safetensors index and all its shards. Qwen4 uses `tiktoken.model`. The tested Inkling directory contains `tokenizer.json` and `mtp.safetensors`. Use the quantized layouts listed in the [quick start](../README.md#2-start-the-server). The server detects Inkling from `config.json`.

### Inkling-2-Mini

Stop any server already using port 8098 before running this example.

```bash
MODEL_DIR="$HOME/models/inkling-2-mini-mlx-4bit"
./zig-out/bin/nanovk serve "$MODEL_DIR" \
  --host 127.0.0.1 --port 8098 --model-name local \
  --max-ctx 4096
```

### Qwen4 server options

| Option | When to use it |
|---|---|
| `--gpu 0000:02:00.0` | Select a device by PCI address on a multi-GPU host. Use the address of your GPU. |
| `--kv-q8` | Reduce KV memory for longer contexts. |
| `--max-batch-slots 2` | Serve concurrent requests. Qwen4 supports up to eight slots, each with its own state. |
| `--no-prefix-cache` | Disable reuse across requests, for example when measuring uncached prefill. |
| `--model-name local` | Give clients a stable name independent of the checkpoint directory. |
| `--io-timeout 30` | Set socket I/O timeouts in seconds. |

### Intel Meteor Lake

The default path uses SIMD16 with FP16 arithmetic on compatible Intel integrated GPUs without cooperative matrix hardware. Run `./zig-out/bin/nanovk xmx-test` and look for `simd16=true, alu_gemm=true` on the first line.

For comparisons, set `NANOVK_NO_ALU_GEMM=1` to disable the Qwen4 ALU path or `NANOVK_NO_SIMD16=1` to disable the Meteor Lake SIMD16 kernels. `NANOVK_ADAPTIVE_MOE=1` opts into experimental expert tiling. Unset the variables to restore defaults. [See the measured trade-offs](benchmarks.md#intel-meteor-lake).

### Discrete GPUs

No special driver env vars needed: `nanovk` automatically detects `discreteGpu`, selects full-VRAM mode on `>= 20 GiB` free VRAM (or multi-slab `HotExpertCache` via `VK_EXT_memory_budget` on 8-16 GB cards), enables `Q8_0` KV cache, and enforces Wave32 on AMD RDNA.

On desktop GPUs (active `WAYLAND_DISPLAY`/`DISPLAY`, or any discrete GPU `<= 12 GiB`), `nanovk` automatically reserves **1 GiB** of compositor headroom and enables **elastic `HotExpertCache`** (`256 MiB` slabs): it polls `VK_EXT_memory_budget` once per second while idle (and between requests), immediately shedding slabs in `< 2 ms` if free VRAM drops below the low watermark (default `768 MiB` Vulkan budget ≈ `~1.25 GiB` `nvidia-smi` free) and smoothly reclaiming slabs after a 10 s cooldown when VRAM frees up.

| Env Var | Default | Purpose |
|---|---|---|
| `NANOVK_VRAM_RESERVE_MB` | `1024` (desktop / `<= 12 GiB`), `0` (headless `> 12 GiB`) | Compositor VRAM headroom (MiB). Set `0` on dedicated headless boxes for maximum cache size. |
| `NANOVK_VRAM_MB` | unset (auto) | Optional hard upper cap (MiB) on weights + `HotExpertCache` (clamped to safe available VRAM). |
| `NANOVK_ELASTIC_CACHE` | auto (`1` when reserve > 0) | Set `0` to disable live `256 MiB` slab shrink/grow, or `1` to force it on. |

```bash
# Example: 32K ctx on 8 GB VRAM (or --max-ctx 65536 on 16-32 GB VRAM)
./zig-out/bin/nanovk serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --host 127.0.0.1 \
  --port 8098 \
  --max-ctx 32768 \
  --kv-q8 \
  --temp 0.6 \
  --max-tokens 8192

# Example: Multi-GPU PCI pinning + disabled prefix cache + continuous micro-batching (OpenAI + Ollama API)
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

### Intel Arc Xe3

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

## API examples

The examples use the name `local` from the quick start. If you launched a server with a different name, select a model from `/v1/models`. OpenAI streaming uses server-sent events. Ollama streaming uses newline-delimited JSON.

```bash
curl -s http://127.0.0.1:8098/health
curl -s http://127.0.0.1:8098/v1/models
curl -s http://127.0.0.1:8098/api/tags
curl -sN http://127.0.0.1:8098/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "Write a fast binary search in Zig."}],
    "max_tokens": 512,
    "temperature": 0.6,
    "stream": true
  }'

curl -s http://127.0.0.1:8098/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "Return {\"ok\": true} as JSON."}],
    "format": "json",
    "think": false,
    "stream": false
  }'
```

See [model and API details](architecture.md#supported-models--features) for the full endpoint list and how the server handles KV state.
