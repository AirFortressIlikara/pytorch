"""Cross-modal real speech-to-text demo on LG200 (`torch_lggpu`): OpenAI Whisper-Small (244M).

Runs unmodified HuggingFace `WhisperForConditionalGeneration` + `WhisperFeatureExtractor` +
`AutoTokenizer` + official `model.generate()` on real 16kHz English speech (`jfk.wav`):
  - Audio Encoder (Conv1d + 12-layer Transformer, seq=1500, d=768, ffn=3072) -> INT8 MMA GPU prefill
  - Text Decoder (12-layer Cross-Attention + Self-Attention) -> INT8 VRAM GEMV decode
  - Compares transcription & wall-clock latency against same-weight CPU reference!

Usage on LG200:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg \
      python3 ~/whisper_demo.py --model-dir ~/models/whisper-small --wav ~/models/whisper-small/jfk.wav
"""

import argparse
import os
import time
import wave

import numpy as np
import torch

assert torch._C._get_privateuse1_backend_name() == "lggpu", "lggpu autoload failed!"

import torch_lggpu
from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperForConditionalGeneration


def load_wav_16k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000, (
            f"Expected 16kHz 16-bit mono WAV, got {wf.getparams()}"
        )
        pcm = wf.readframes(wf.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def main():
    ap = argparse.ArgumentParser(description="Whisper-Small real speech-to-text on LG200")
    ap.add_argument("--model-dir", default=os.path.expanduser("~/models/whisper-small"))
    ap.add_argument("--wav", default=os.path.expanduser("~/models/whisper-small/jfk.wav"))
    ap.add_argument("--quant", default="int8", choices=["int8", "int4"])
    ap.add_argument("--skip-cpu", action="store_true")
    args = ap.parse_args()

    audio = load_wav_16k(args.wav)
    dur_s = len(audio) / 16000.0
    fe = WhisperFeatureExtractor.from_pretrained(args.model_dir)
    tok = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    # Pad/trim to 30s (480,000 samples) and extract 80-bin log-mel via NumPy (PyTorch built w/o NumPy ABI)
    padded = np.zeros(480000, dtype=np.float32)
    n_copy = min(len(audio), 480000)
    padded[:n_copy] = audio[:n_copy]
    feats_np = np.ascontiguousarray(fe._np_extract_fbank_features(padded[None, :], "cpu"), dtype=np.float32)
    feats = torch.frombuffer(bytearray(feats_np.tobytes()), dtype=torch.float32).reshape(feats_np.shape).clone()
    print(f"[audio] {args.wav} ({dur_s:.2f}s) -> log-mel {tuple(feats.shape)}", flush=True)

    # 1. CPU reference (same quantized weights)
    cpu_text = None
    cpu_ms = 0.0
    if not args.skip_cpu:
        m_cpu = torch_lggpu.from_pretrained_lggpu(
            WhisperForConditionalGeneration,
            args.model_dir,
            quant=args.quant,
            device="cpu",
            compile_model=False,
            mma_prefill=False,
            host_fp16_embed=False,
        )
        with torch.no_grad():
            t0 = time.perf_counter()
            enc_c = m_cpu.get_encoder()(feats)
            t_enc_c = (time.perf_counter() - t0) * 1e3
            t1 = time.perf_counter()
            out_c = m_cpu.generate(
                input_features=feats,
                max_new_tokens=64,
                do_sample=False,
            )
            cpu_ms = (time.perf_counter() - t1) * 1e3
        cpu_text = tok.decode(out_c[0].tolist(), skip_special_tokens=True).strip()
        print(f"[CPU ref] encoder={t_enc_c:.1f}ms | full_generate={cpu_ms:.1f}ms | text={cpu_text!r}", flush=True)
        del m_cpu

    # 2. LG200 GPU (INT8/INT4 + MMA Encoder prefill + VRAM GEMV Decoder)
    t_l0 = time.perf_counter()
    m_dev = torch_lggpu.from_pretrained_lggpu(
        WhisperForConditionalGeneration,
        args.model_dir,
        quant=args.quant,
        device="lggpu",
        compile_model=False,
        mma_prefill=True,
        host_fp16_embed=False,
    )
    print(f"[load] WhisperForConditionalGeneration ({args.quant.upper()}) on lggpu in {time.perf_counter()-t_l0:.2f}s", flush=True)

    feats_d = feats.to("lggpu")
    with torch.no_grad():
        # Warmup 1 encoder pass
        _ = m_dev.get_encoder()(feats_d)
        t0 = time.perf_counter()
        _ = m_dev.get_encoder()(feats_d)
        t_enc_d = (time.perf_counter() - t0) * 1e3

        t1 = time.perf_counter()
        out_d = m_dev.generate(
            input_features=feats_d,
            max_new_tokens=64,
            do_sample=False,
        )
        dev_ms = (time.perf_counter() - t1) * 1e3

    dev_text = tok.decode(out_d[0].tolist(), skip_special_tokens=True).strip()
    _, _, _, v_pack = torch_lggpu.vram_state()
    print(
        f"[LG200] encoder={t_enc_d:.1f}ms | full_generate={dev_ms:.1f}ms "
        f"(RTF={dev_ms/(dur_s*1000):.2f}x) | vram_pack={v_pack/(1<<20):.0f}MiB",
        flush=True,
    )
    print(f"[LG200 transcript] {dev_text}", flush=True)
    if cpu_text is not None:
        print(
            f"[compare vs CPU] encoder_speedup={t_enc_c/t_enc_d:.2f}x | "
            f"e2e_speedup={cpu_ms/dev_ms:.2f}x | exact_text_match={dev_text == cpu_text}",
            flush=True,
        )


if __name__ == "__main__":
    main()
