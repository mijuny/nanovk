#!/usr/bin/env python3
"""Compile all 40 Qwen4-35B-A3B Shared Expert layers to H13 S=256 .anec programs for Dual-ANE prefill.

Per layer l in 0..39:
  - L{l:02d}_gu.anec:   [256, 2048] x [1024, 2048]^T -> [256, 1024]  (gate_proj stacked on up_proj)
  - L{l:02d}_down.anec: [256,  512] x [2048,  512]^T -> [256, 2048]  (down_proj)

Pure CPU safetensors + NumPy affine8 g=128 dequantization (zero GPU memory used).
"""
import concurrent.futures
import json
import mmap
import os
import shutil
import struct
import subprocess
import sys
import time
import numpy as np

MODEL_DIR = os.path.expanduser("~/models/qwen4-35b-a3b-oq4e-mtp")
OUT_ROOT = os.path.expanduser("~/src/qwen4-ane-work/se_prefill_s256")
HWXC = os.path.expanduser("~/src/mil-hwx-compiler/build/mil-hwxc")

MIL_GU = """program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [256, 2048]> x) {
    bool f = const()[name = string("f"), val = bool(false)];
    bool ty = const()[name = string("ty"), val = bool(true)];
    tensor<fp16, [1024, 2048]> w = const()[name = string("w"), val = tensor<fp16, [1024, 2048]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, [256, 1024]> product = matmul(transpose_x = f, transpose_y = ty, x = x, y = w)[name = string("product")];
  } -> (product);
}
"""

MIL_DOWN = """program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [256, 512]> x) {
    bool f = const()[name = string("f"), val = bool(false)];
    bool ty = const()[name = string("ty"), val = bool(true)];
    tensor<fp16, [2048, 512]> w = const()[name = string("w"), val = tensor<fp16, [2048, 512]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, [256, 2048]> product = matmul(transpose_x = f, transpose_y = ty, x = x, y = w)[name = string("product")];
  } -> (product);
}
"""


def bf16_bytes_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


def dequant_affine8_g128(w_u32: np.ndarray, s_u16: np.ndarray, b_u16: np.ndarray) -> np.ndarray:
    m, kw = w_u32.shape
    k = kw * 4
    w_u8 = np.ascontiguousarray(w_u32).view(np.uint8).reshape(m, k)
    sc = np.repeat(bf16_bytes_to_f32(s_u16), 128, axis=1)
    bi = np.repeat(bf16_bytes_to_f32(b_u16), 128, axis=1)
    return (w_u8.astype(np.float32) * sc + bi).astype("<f2")


def compile_job(args):
    name, mil_src, w_bytes = args
    final_anec = os.path.join(OUT_ROOT, f"{name}.anec")
    if os.path.exists(final_anec):
        return final_anec
    tmp_dir = os.path.join(OUT_ROOT, f"_tmp_{name}")
    os.makedirs(os.path.join(tmp_dir, "model"), exist_ok=True)
    os.makedirs(os.path.join(tmp_dir, "out"), exist_ok=True)
    header = b"\0" * 64 + struct.pack("<IIQQ", 0xDEADBEEF, 0, len(w_bytes), 88)
    with open(os.path.join(tmp_dir, "model", "weights.bin"), "wb") as f:
        f.write(header + w_bytes)
    with open(os.path.join(tmp_dir, "matvec.mil"), "w") as f:
        f.write(mil_src)
    r = subprocess.run(
        [
            HWXC,
            "--mil", os.path.join(tmp_dir, "matvec.mil"),
            "--model-root", os.path.join(tmp_dir, "model") + "/",
            "--target", "H13",
            "--output", os.path.join(tmp_dir, "out") + "/",
        ],
        capture_output=True,
        text=True,
    )
    out_anec = os.path.join(tmp_dir, "out", "program-0.anec")
    if r.returncode != 0 or not os.path.exists(out_anec):
        raise RuntimeError(f"mil-hwxc failed for {name}: {r.stdout}\n{r.stderr}")
    shutil.move(out_anec, final_anec)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return final_anec


def main():
    t0 = time.perf_counter()
    os.makedirs(OUT_ROOT, exist_ok=True)
    idx = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"]

    # Group required tensors by shard file
    shard_keys = {}
    for l in range(40):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            base = f"language_model.model.layers.{l}.mlp.shared_expert.{proj}"
            for suf in ("weight", "scales", "biases"):
                k = f"{base}.{suf}"
                shard_keys.setdefault(idx[k], []).append(k)

    raw = {}
    for sh, keys in shard_keys.items():
        path = os.path.join(MODEL_DIR, sh)
        with open(path, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            hlen = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hlen])
            base_off = 8 + hlen
            for k in keys:
                meta = hdr[k]
                s0, s1 = meta["data_offsets"]
                dt = np.uint32 if meta["dtype"] == "U32" else np.uint16
                raw[k] = np.frombuffer(mm, dtype=dt, count=(s1 - s0) // np.dtype(dt).itemsize, offset=base_off + s0).reshape(meta["shape"]).copy()
            mm.close()
    jobs = []
    for l in range(40):
        def load_proj(proj):
            base = f"language_model.model.layers.{l}.mlp.shared_expert.{proj}"
            return dequant_affine8_g128(raw[f"{base}.weight"], raw[f"{base}.scales"], raw[f"{base}.biases"])

        wg = load_proj("gate_proj")  # [512, 2048]
        wu = load_proj("up_proj")    # [512, 2048]
        wd = load_proj("down_proj")  # [2048, 512]
        assert wg.shape == (512, 2048) and wu.shape == (512, 2048) and wd.shape == (2048, 512)
        wgu = np.ascontiguousarray(np.concatenate([wg, wu], axis=0))  # [1024, 2048]
        jobs.append((f"L{l:02d}_gu", MIL_GU, wgu.tobytes()))
        jobs.append((f"L{l:02d}_down", MIL_DOWN, np.ascontiguousarray(wd).tobytes()))

    print(f"Dequantized 40 layers ({len(jobs)} jobs) in {time.perf_counter()-t0:.2f}s; compiling with mil-hwxc...", flush=True)
    t1 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        done = list(ex.map(compile_job, jobs))
    total_mb = sum(os.path.getsize(p) for p in done) / (1024 * 1024)
    print(f"Compiled {len(done)} H13 S=256 .anec programs ({total_mb:.1f} MiB) in {time.perf_counter()-t1:.2f}s -> {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
