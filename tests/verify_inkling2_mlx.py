#!/usr/bin/env python3
"""End-to-end Inkling 2 Mini parity & speed test: omarchy-nano (Zig + Vulkan BDA) vs omarchy-mlx."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

MODEL_DIR = "/home/mikko/models/inkling-2-mini-mlx-4bit"
EXE = "/home/mikko/src/omarchy-nano/zig-out/bin/omarchy-nano"


def main() -> int:
    # Load tokenizer only first (cheap) to encode prompt
    sys.path.insert(0, "/home/mikko/.local/share/inkling2-omarchy-mlx-lm")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    prompt_str = tok.apply_chat_template(
        [{"role": "user", "content": "Explain ARM64 4-level page tables in 3 concise bullet points."}],
        add_generation_prompt=True,
        tokenize=False,
    )
    prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
    ids_csv = ",".join(str(x) for x in prompt_ids)
    print(f"Prompt tokens ({len(prompt_ids)}): {prompt_ids[:10]} ...")

    env = os.environ.copy()
    env["VK_ICD_FILENAMES"] = "/home/mikko/src/mesa-borealis-icd/install/share/vulkan/icd.d/asahi_icd.aarch64.json"
    env["AGX_HOIST_ADDR"] = "1"
    env["AGX_SMART_WAITS"] = "1"

    with tempfile.TemporaryDirectory(prefix="omarchy_nano_ink_") as tmp:
        logits_path = Path(tmp) / "nano_logits.bin"
        print("\n=== 1. Running omarchy-nano (Zig + Borealis Vulkan BDA) ===")
        proc = subprocess.run(
            [EXE, "inkling-gen", MODEL_DIR, ids_csv, "64", str(logits_path)],
            env=env,
            capture_output=True,
            text=True,
        )
        print(proc.stderr)
        if proc.returncode != 0:
            print("omarchy-nano FAILED:", proc.returncode)
            return proc.returncode

        nano_ids = []
        for line in proc.stderr.splitlines():
            if line.startswith("Generated IDs:"):
                nano_ids = [int(x) for x in line.split(":", 1)[1].strip().split()]
        nano_logits = np.frombuffer(logits_path.read_bytes(), dtype=np.float32)
        print("omarchy-nano decoded text:")
        print(tok.decode(nano_ids))

        # Run MLX reference AFTER omarchy-nano has exited (64 GB RAM rule!)
        print("\n=== 2. Running omarchy-mlx Reference (same prompt, greedy) ===")
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.generate import stream_generate
        from mlx_lm.sample_utils import make_sampler

        model, mlx_tok = load(MODEL_DIR)
        cache = model.make_cache()
        ref_logits_mx = model(mx.array([prompt_ids]), cache=cache)[0, -1, :]
        mx.eval(ref_logits_mx)
        ref_logits = np.asarray(ref_logits_mx.astype(mx.float32))

        mlx_ids = []
        for r in stream_generate(model, mlx_tok, prompt=prompt_ids, max_tokens=64, sampler=make_sampler(temp=0.0)):
            mlx_ids.append(int(r.token))

        diff = np.abs(ref_logits - nano_logits)
        cos = float(np.dot(ref_logits, nano_logits) / (np.linalg.norm(ref_logits) * np.linalg.norm(nano_logits) + 1e-12))
        ref_top5 = np.argsort(-ref_logits)[:5].tolist()
        nano_top5 = np.argsort(-nano_logits)[:5].tolist()
        exact_prefix = 0
        for a, b in zip(mlx_ids, nano_ids):
            if a == b:
                exact_prefix += 1
            else:
                break

        print("\n=== 3. Full-Model Parity Summary ===")
        print(f"  Logits cosine   : {cos:.8f}")
        print(f"  Logits max_abs  : {float(np.max(diff)):.6f} | mean_abs: {float(np.mean(diff)):.6f}")
        print(f"  MLX  top-5      : {ref_top5} (vals={[round(float(ref_logits[i]), 3) for i in ref_top5]})")
        print(f"  Nano top-5      : {nano_top5} (vals={[round(float(nano_logits[i]), 3) for i in nano_top5]})")
        print(f"  Exact greedy match prefix: {exact_prefix}/{len(mlx_ids)}")
        print(f"  MLX  first 12   : {mlx_ids[:12]}")
        print(f"  Nano first 12   : {nano_ids[:12]}")
        return 0 if (cos >= 0.999 and ref_top5[0] == nano_top5[0]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
