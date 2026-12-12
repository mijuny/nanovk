# nanovk

Run **Qwen4-35B-A3B** and **Inkling-2-Mini** locally on Linux with Vulkan. One Zig executable provides a command-line runner and an HTTP server for OpenAI and Ollama clients. It works on NVIDIA RTX, AMD Radeon, Intel Arc and Apple Silicon running Asahi Linux.

[Quick start](#quick-start) · [Hardware and serving guide](docs/serving.md) · [Benchmarks](docs/benchmarks.md) · [Architecture](docs/architecture.md) · [Releases](https://github.com/mijuny/nanovk/releases)

**New in v0.10.0** · Intel Meteor Lake now uses SIMD16 kernels for both models. On a Core Ultra 7 165H, Qwen4 generated **26.75 tokens/s** with multi-token prediction (MTP) and **20.47 tokens/s** with plain decoding. Both runs generated the same 128 token IDs. [See the test conditions and trade-offs](docs/benchmarks.md#intel-meteor-lake).

## Quick start

### 1. Build and check your GPU

Install Zig 0.16.0, `glslc` from shaderc, the Vulkan headers and loader, and a Vulkan 1.3 driver with buffer device address support. The build embeds the compute shaders. Inference runs without Python.

```bash
git clone https://github.com/mijuny/nanovk.git
cd nanovk
zig build -Doptimize=ReleaseFast
./zig-out/bin/nanovk info
```

If the Vulkan headers or libraries are under `~/.local`, add `--search-prefix "$HOME/.local"` to the build command.

### 2. Start the server

Supply a local checkpoint directory with the model configuration, tokenizer and safetensors shards. Download weights separately. The examples use these layouts.

| Model | Tested checkpoint | Features |
|---|---|---|
| Qwen4-35B-A3B | `qwen4-35b-a3b-oq4e-mtp` | Speculative decoding, prompt lookup, up to 8 concurrent slots |
| Inkling-2-Mini | `inkling-2-mini-mlx-4bit` | Markov MTP, prefix caching, streaming chat |

```bash
MODEL_DIR="$HOME/models/qwen4-35b-a3b-oq4e-mtp"
./zig-out/bin/nanovk serve "$MODEL_DIR" \
  --host 127.0.0.1 --port 8098 --model-name local \
  --max-ctx 4096 --kv-q8
```

For Inkling, use the [Inkling launch command](docs/serving.md#inkling-2-mini). On smaller GPUs, nanovk can keep some weights in system RAM. [Check hardware and memory requirements](docs/serving.md#hardware-and-memory).

### 3. Send a request

In a second terminal, check the server and stream a chat response.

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

Point an OpenAI client at `http://127.0.0.1:8098/v1` or an Ollama client at `http://127.0.0.1:8098`. Use `local` as the model name. [More requests and server options](docs/serving.md#api-examples).

## Performance

Selected **Qwen4-35B-A3B** CLI results in generated tokens per second. Higher is faster. MTP verifies draft tokens in batches, so its benefit depends on how often the model accepts a draft.

| GPU | Plain decode | With MTP |
|---|---:|---:|
| [NVIDIA RTX 5090](docs/benchmarks.md#nvidia-rtx-5090) | 233.1 | 361.9 |
| [Apple M1 Ultra](docs/benchmarks.md#apple-m1-ultra) | 81.4 | 106.4 |
| [AMD Radeon RX 9060 XT](docs/benchmarks.md#amd-radeon-rx-9060-xt) | 62.9 | 78.7 |
| [NVIDIA RTX 3070 Ti](docs/benchmarks.md#nvidia-rtx-3070-ti) | 48.5 | 52.8 |
| [Intel Arc B390](docs/benchmarks.md#intel-arc-b390) | 30.3 | 44.1 |
| [Intel Meteor Lake](docs/benchmarks.md#intel-meteor-lake) | 20.47 | 26.75 |

Meteor Lake was tested on v0.10.0. The other rows come from earlier releases. Prompts, cache settings, draft lengths and memory placement vary by system.

**[Full benchmark tables and reproduction commands →](docs/benchmarks.md)**

## Development

Run `zig build test -Doptimize=ReleaseFast` for the unit test suite. See the [GPU checks](docs/benchmarks.md#run-the-benchmarks) for model parity, prefill timing and concurrent decoding. The [architecture guide](docs/architecture.md) maps the source tree and explains how the Vulkan kernels work.

[MIT license](LICENSE)
