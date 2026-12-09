#!/usr/bin/env python3
"""Compile M7 Dual-ANE S=128 prefill weight banks for Qwen4-35B-A3B on H13J.

Splits S=512 prefill across Borealis GPU (tokens 0..255) || Dual-ANE (tokens 256..511,
with accel0 handling 128 tokens and accel1 handling 128 tokens):

  1. 30x GDN out_proj  ([128, 4096] x [2048, 4096]^T -> [128, 2048] FP16)
     -> ~/src/qwen4-ane-work/gdn_out_prefill_s128/L{l:02d}_gdn_out.anec
  2. 30x GDN in_proj_qkv ([128, 2048] x [8192, 2048]^T -> [128, 8192] FP16)
     -> ~/src/qwen4-ane-work/gdn_qkv_prefill_s128/L{l:02d}_gdn_qkv.anec
  3. 10x FullAttn q_proj ([128, 2048] x [8192, 2048]^T -> [128, 8192] FP16)
     -> ~/src/qwen4-ane-work/attn_q_prefill_s128/L{l:02d}_attn_q.anec

All weights are affine8 g=64 dequantized from the Qwen4-35B-A3B safetensors checkpoint
to IEEE FP16 and compiled via mil-hwxc --target H13.
"""
import concurrent.futures
import json
import mmap
import os
import shutil
import struct
import subprocess
import time
import numpy as np

MODEL_DIR = os.path.expanduser("~/models/qwen4-35b-a3b-oq4e-mtp")
WORK_ROOT = os.path.expanduser("~/src/qwen4-ane-work")
HWXC = os.path.expanduser("~/src/mil-hwx-compiler/build/mil-hwxc")

BANKS = [
    {
        "label": "GDN out_proj",
        "out_dir": os.path.join(WORK_ROOT, "gdn_out_prefill_s128"),
        "layers": [l for l in range(40) if (l + 1) % 4 != 0],
        "key_fmt": "language_model.model.layers.{l}.linear_attn.out_proj",
        "name_fmt": "L{l:02d}_gdn_out",
        "S": 128,
        "K": 4096,
        "N": 2048,
    },
    {
        "label": "GDN in_proj_qkv",
        "out_dir": os.path.join(WORK_ROOT, "gdn_qkv_prefill_s128"),
        "layers": [l for l in range(40) if (l + 1) % 4 != 0],
        "key_fmt": "language_model.model.layers.{l}.linear_attn.in_proj_qkv",
        "name_fmt": "L{l:02d}_gdn_qkv",
        "S": 128,
        "K": 2048,
        "N": 8192,
    },
    {
        "label": "FullAttn q_proj",
        "out_dir": os.path.join(WORK_ROOT, "attn_q_prefill_s128"),
        "layers": [l for l in range(40) if (l + 1) % 4 == 0],
        "key_fmt": "language_model.model.layers.{l}.self_attn.q_proj",
        "name_fmt": "L{l:02d}_attn_q",
        "S": 128,
        "K": 2048,
        "N": 8192,
    },
    {
        "label": "FullAttn Q-only (column-split)",
        "out_dir": os.path.join(WORK_ROOT, "attn_q_only_prefill_s256"),
        "layers": [l for l in range(40) if (l + 1) % 4 == 0],
        "key_fmt": "language_model.model.layers.{l}.self_attn.q_proj",
        "name_fmt": "L{l:02d}_attn_q_only",
        "S": 256,
        "K": 2048,
        "N": 4096,
        "q_split": 0,  # [16, 2, 256, 2048][:, 0, :, :] -> [4096, 2048]
    },
    {
        "label": "FullAttn attn_output_gate (column-split)",
        "out_dir": os.path.join(WORK_ROOT, "attn_gate_prefill_s256"),
        "layers": [l for l in range(40) if (l + 1) % 4 == 0],
        "key_fmt": "language_model.model.layers.{l}.self_attn.q_proj",
        "name_fmt": "L{l:02d}_attn_gate",
        "S": 256,
        "K": 2048,
        "N": 4096,
        "q_split": 1,  # [16, 2, 256, 2048][:, 1, :, :] -> [4096, 2048]
    },
    {
        "label": "FullAttn o_proj",
        "out_dir": os.path.join(WORK_ROOT, "attn_o_prefill_s128"),
        "layers": [l for l in range(40) if (l + 1) % 4 == 0],
        "key_fmt": "language_model.model.layers.{l}.self_attn.o_proj",
        "name_fmt": "L{l:02d}_attn_o",
        "S": 128,
        "K": 4096,
        "N": 2048,
    },
]


def make_mil(S: int, K: int, N: int) -> str:
    return f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, [{S}, {K}]> x) {{
    bool f = const()[name = string("f"), val = bool(false)];
    bool ty = const()[name = string("ty"), val = bool(true)];
    tensor<fp16, [{N}, {K}]> w = const()[name = string("w"), val = tensor<fp16, [{N}, {K}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, [{S}, {N}]> product = matmul(transpose_x = f, transpose_y = ty, x = x, y = w)[name = string("product")];
  }} -> (product);
}}
"""


def bf16_bytes_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


def dequant_affine8_g64(w_u32: np.ndarray, s_u16: np.ndarray, b_u16: np.ndarray) -> np.ndarray:
    m, kw = w_u32.shape
    k = kw * 4
    w_u8 = np.ascontiguousarray(w_u32).view(np.uint8).reshape(m, k)
    sc = np.repeat(bf16_bytes_to_f32(s_u16), 64, axis=1)
    bi = np.repeat(bf16_bytes_to_f32(b_u16), 64, axis=1)
    return (w_u8.astype(np.float32) * sc + bi).astype("<f2")


def compile_job(args):
    out_dir, name, mil_src, w_bytes = args
    final_anec = os.path.join(out_dir, f"{name}.anec")
    if os.path.exists(final_anec):
        return final_anec
    tmp_dir = os.path.join(out_dir, f"_tmp_{name}")
    os.makedirs(os.path.join(tmp_dir, "model"), exist_ok=True)
    os.makedirs(os.path.join(tmp_dir, "out"), exist_ok=True)
    try:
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
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return final_anec


def load_raw_tensors(idx: dict, bases: list[str]) -> dict:
    shard_keys = {}
    for base in bases:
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
                raw[k] = np.frombuffer(
                    mm, dtype=dt, count=(s1 - s0) // np.dtype(dt).itemsize, offset=base_off + s0
                ).reshape(meta["shape"]).copy()
            mm.close()
    return raw


def compile_bank(idx: dict, bank: dict):
    out_dir = bank["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    S, K, N = bank["S"], bank["K"], bank["N"]
    mil_src = make_mil(S, K, N)

    t0 = time.perf_counter()
    layers = bank["layers"]
    bases = [bank["key_fmt"].format(l=l) for l in layers]

    # Only load shards for layers not already compiled
    todo_layers = []
    todo_bases = []
    for l, base in zip(layers, bases):
        name = bank["name_fmt"].format(l=l)
        if not os.path.exists(os.path.join(out_dir, f"{name}.anec")):
            todo_layers.append(l)
            todo_bases.append(base)

    if todo_layers:
        raw = load_raw_tensors(idx, todo_bases)
        jobs = []
        for l, base in zip(todo_layers, todo_bases):
            w = dequant_affine8_g64(raw[f"{base}.weight"], raw[f"{base}.scales"], raw[f"{base}.biases"])
            if "q_split" in bank:
                # q_proj is [8192, 2048] = [16 heads, 2 (Q=0, gate=1), 256, 2048]
                w = np.ascontiguousarray(w.reshape(16, 2, 256, K)[:, bank["q_split"], :, :].reshape(N, K))
            assert w.shape == (N, K), f"Unexpected shape {w.shape} for {base}, expected {(N, K)}"
            name = bank["name_fmt"].format(l=l)
            jobs.append((out_dir, name, mil_src, np.ascontiguousarray(w).tobytes()))
        del raw
        print(
            f"[{bank['label']}] Dequantized {len(jobs)} layers ({N}x{K}) in {time.perf_counter()-t0:.2f}s; compiling with mil-hwxc...",
            flush=True,
        )
        t1 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(compile_job, jobs))
        print(
            f"[{bank['label']}] Compiled {len(jobs)} kernels in {time.perf_counter()-t1:.2f}s",
            flush=True,
        )
    else:
        print(f"[{bank['label']}] All {len(layers)} kernels already compiled, skipping.", flush=True)

    all_files = [os.path.join(out_dir, f"{bank['name_fmt'].format(l=l)}.anec") for l in layers]
    for p in all_files:
        assert os.path.exists(p), f"Missing output {p}"
    total_bytes = sum(os.path.getsize(p) for p in all_files)
    print(
        f"[{bank['label']}] READY: {len(all_files)} files, {total_bytes / (1024 * 1024):.2f} MiB ({total_bytes} B) -> {out_dir}",
        flush=True,
    )


def main():
    t_all = time.perf_counter()
    with open(os.path.join(MODEL_DIR, "model.safetensors.index.json")) as f:
        idx = json.load(f)["weight_map"]
    for bank in BANKS:
        compile_bank(idx, bank)
    print(f"All M7 banks complete in {time.perf_counter()-t_all:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
