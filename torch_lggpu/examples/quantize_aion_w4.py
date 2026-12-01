"""Host-side bf16 safetensors -> LG200 W4A32 (group_size=128) quantizer for microsoft/Aion-1.0-Instruct-2.3B.

Pure NumPy + struct (no host PyTorch required). Pre-fuses sibling `q/k/v` -> `qkv` and
`gate/up` -> `gate_up` so the LG200 board holds ZERO duplicate GTT weight copies and fits
all 2.29B parameters inside LG200's 2 GB BIOS VRAM (~1,247 MiB packed).
"""

import json
import mmap
import os
import struct
import sys
import time
import numpy as np


def read_safetensors_header(path: str):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return hdr, 8 + hdr_len


def load_tensor_f32(mm: mmap.mmap, data_off: int, meta: dict) -> np.ndarray:
    dtype = meta["dtype"]
    shape = tuple(meta["shape"])
    s, e = meta["data_offsets"]
    buf = memoryview(mm)[data_off + s : data_off + e]
    if dtype == "BF16":
        u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        return f32
    if dtype == "F16":
        return np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
    raise ValueError(f"Unsupported dtype {dtype}")


def quantize_w4_np(w_f32: np.ndarray, group_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Exact match to torch_lggpu.Int4Linear: signed 4-bit [-8, 7], low nibble = even k."""
    n, k = w_f32.shape
    assert k % group_size == 0, f"k={k} not multiple of {group_size}"
    wg = w_f32.reshape(n, k // group_size, group_size)
    sc = (np.maximum(np.abs(wg).max(axis=2), 1e-8) / 7.0).astype(np.float32)
    q = np.clip(np.rint(wg / sc[:, :, None]), -8, 7).astype(np.int8).reshape(n, k)
    qu = q.view(np.uint8)
    w_packed = ((qu[:, 0::2] & np.uint8(0x0F)) | ((qu[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)
    return np.ascontiguousarray(w_packed), np.ascontiguousarray(sc)


def save_safetensors_np(tensors: dict[str, np.ndarray], out_path: str):
    DTYPE_MAP = {
        np.dtype(np.uint8): "U8",
        np.dtype(np.int8): "I8",
        np.dtype(np.float16): "F16",
        np.dtype(np.float32): "F32",
    }
    header = {}
    off = 0
    order = []
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        dt = DTYPE_MAP[arr.dtype]
        nbytes = arr.nbytes
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + nbytes]}
        off += nbytes
        order.append(arr)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for arr in order:
            f.write(arr.tobytes())
    os.replace(tmp_path, out_path)


def main():
    model_dir = sys.argv[1] if len(sys.argv) > 1 else "work/models/Aion-1.0-Instruct-2.3B"
    in_path = os.path.join(model_dir, "model.safetensors")
    out_path = os.path.join(model_dir, "aion_1_0_2.3b_w4.safetensors")
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)

    t0 = time.perf_counter()
    hdr, data_off = read_safetensors_header(in_path)
    n_layers = int(cfg["num_hidden_layers"])
    print(f"Input safetensors: {len(hdr) - (1 if '__metadata__' in hdr else 0)} tensors, {n_layers} layers")

    out: dict[str, np.ndarray] = {}
    with open(in_path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            # 1. Tied embed_tokens + lm_head
            emb_f32 = load_tensor_f32(mm, data_off, hdr["model.embed_tokens.weight"])
            print(f"  embed_tokens: {emb_f32.shape} -> fp16 + W4A32 lm_head...", flush=True)
            out["embed_tokens.fp16"] = emb_f32.astype(np.float16)
            # Slabbed quantize for 200029 x 2048 lm_head
            n_v, k_v = emb_f32.shape
            lm_w = np.empty((n_v, k_v // 2), dtype=np.uint8)
            lm_s = np.empty((n_v, k_v // 128), dtype=np.float32)
            for r0 in range(0, n_v, 16384):
                r1 = min(n_v, r0 + 16384)
                wp, sc = quantize_w4_np(emb_f32[r0:r1], 128)
                lm_w[r0:r1] = wp
                lm_s[r0:r1] = sc
            out["lm_head.w4"] = lm_w
            out["lm_head.s"] = lm_s
            del emb_f32

            out["norm.weight"] = load_tensor_f32(mm, data_off, hdr["model.norm.weight"])

            # 2. All 28 layers (pre-fused qkv and gate_up!)
            for i in range(n_layers):
                p = f"model.layers.{i}"
                out[f"L{i}.in_norm"] = load_tensor_f32(mm, data_off, hdr[f"{p}.input_layernorm.weight"])
                out[f"L{i}.post_norm"] = load_tensor_f32(mm, data_off, hdr[f"{p}.post_attention_layernorm.weight"])
                out[f"L{i}.q_norm"] = load_tensor_f32(mm, data_off, hdr[f"{p}.self_attn.q_norm.weight"])
                out[f"L{i}.k_norm"] = load_tensor_f32(mm, data_off, hdr[f"{p}.self_attn.k_norm.weight"])

                q = load_tensor_f32(mm, data_off, hdr[f"{p}.self_attn.q_proj.weight"])
                k = load_tensor_f32(mm, data_off, hdr[f"{p}.self_attn.k_proj.weight"])
                v = load_tensor_f32(mm, data_off, hdr[f"{p}.self_attn.v_proj.weight"])
                qkv = np.concatenate([q, k, v], axis=0)
                out[f"L{i}.qkv.w4"], out[f"L{i}.qkv.s"] = quantize_w4_np(qkv, 128)
                del q, k, v, qkv

                o = load_tensor_f32(mm, data_off, hdr[f"{p}.self_attn.o_proj.weight"])
                out[f"L{i}.o.w4"], out[f"L{i}.o.s"] = quantize_w4_np(o, 128)
                del o

                g = load_tensor_f32(mm, data_off, hdr[f"{p}.mlp.gate_proj.weight"])
                u = load_tensor_f32(mm, data_off, hdr[f"{p}.mlp.up_proj.weight"])
                gu = np.concatenate([g, u], axis=0)
                out[f"L{i}.gu.w4"], out[f"L{i}.gu.s"] = quantize_w4_np(gu, 128)
                del g, u, gu

                d = load_tensor_f32(mm, data_off, hdr[f"{p}.mlp.down_proj.weight"])
                out[f"L{i}.down.w4"], out[f"L{i}.down.s"] = quantize_w4_np(d, 128)
                del d

                if (i + 1) % 7 == 0 or i == n_layers - 1:
                    print(f"  quantized layer {i + 1}/{n_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)
        finally:
            mm.close()

    print(f"Writing {out_path}...", flush=True)
    save_safetensors_np(out, out_path)
    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Done: {out_path} ({sz_mb:.1f} MiB) in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
