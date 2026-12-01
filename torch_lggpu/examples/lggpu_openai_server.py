"""Zero-dependency OpenAI-compatible HTTP API server for LG200 (`torch_lggpu`).

Serves any HuggingFace causal LM directory over standard OpenAI endpoints:
  - `GET  /health`
  - `GET  /v1/models`
  - `POST /v1/chat/completions` (supports both `stream: true` SSE and `stream: false` JSON)

Pure Python stdlib `http.server` — zero FastAPI / uvicorn / pydantic dependencies!
Works directly with curl, OpenAI Python SDK, Open WebUI, Continue/VSCode, etc.

Usage on LG200:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg \
      python3 ~/lggpu_openai_server.py \
        --model-dir ~/models/Qwen3-1.7B \
        --cache-path ~/models/Qwen3-1.7B/lggpu_w4.safetensors \
        --host 0.0.0.0 --port 8000 --fp16-kv --max-cache-len 8192 2>/dev/null
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

assert torch._C._get_privateuse1_backend_name() == "lggpu", "lggpu autoload failed!"

import torch_lggpu
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache
except ImportError:  # Allow `--help` without HuggingFace installed
    AutoModelForCausalLM = AutoTokenizer = StaticCache = None

# One chat request, not a file upload: a 1 MiB cap keeps a single POST from
# exhausting the 5 GiB board before the JSON parser ever runs.
MAX_REQUEST_BYTES = 1 << 20


class LggpuEngine:
    def __init__(
        self,
        model_dir: str,
        model_name: str,
        quant: str = "int4",
        cache_path: str | None = None,
        fp16_kv: bool = True,
        max_cache_len: int = 8192,
        mma_prefill: bool = True,
        enable_thinking: bool = False,
    ):
        self.model_name = model_name
        self.fp16_kv = fp16_kv
        self.max_cache_len = max_cache_len
        self.enable_thinking = enable_thinking
        self.lock = threading.Lock()

        t0 = time.perf_counter()
        self.tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
        print(f"[server] loaded tokenizer ({len(self.tok)} vocab) in {time.perf_counter()-t0:.2f}s", flush=True)

        t0 = time.perf_counter()
        self.model = torch_lggpu.from_pretrained_lggpu(
            AutoModelForCausalLM,
            model_dir,
            quant=quant,
            device="lggpu",
            compile_model=True,
            mma_prefill=mma_prefill,
            host_fp16_embed=True,
            cache_path=cache_path,
        )
        print(f"[server] loaded {type(self.model).__name__} ({quant}) in {time.perf_counter()-t0:.2f}s", flush=True)

        self.eos_ids = set()
        if self.tok.eos_token_id is not None:
            self.eos_ids.add(int(self.tok.eos_token_id))
        cfg_eos = getattr(self.model.config, "eos_token_id", None)
        if isinstance(cfg_eos, list):
            self.eos_ids.update(int(x) for x in cfg_eos)
        elif cfg_eos is not None:
            self.eos_ids.add(int(cfg_eos))

        # Warmup VRAM pack once before serving requests
        t_w = time.perf_counter()
        with torch.no_grad():
            wc = (
                torch_lggpu.FP16StaticCache(config=self.model.config, max_cache_len=64)
                if self.fp16_kv
                else StaticCache(config=self.model.config, max_cache_len=64)
            )
            wid = torch.tensor([[1]], dtype=torch.long, device="lggpu")
            _ = self.model(input_ids=wid, past_key_values=wc, cache_position=torch.tensor([0], device="lggpu"), use_cache=True)
            _ = self.model(input_ids=wid, past_key_values=wc, cache_position=torch.tensor([1], device="lggpu"), use_cache=True)
        _, _, _, v_pack = torch_lggpu.vram_state()
        print(
            f"[server] ready! warmup={time.perf_counter()-t_w:.2f}s "
            f"vram_pack={v_pack/(1<<20):.0f}MiB gtt_pack={torch_lggpu.pack_bytes()/(1<<20):.0f}MiB",
            flush=True,
        )

    def _format_messages(self, messages: list[dict]) -> str:
        try:
            return self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking
            )
        except TypeError:
            try:
                return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                return "\n".join(f"{m.get('role','user')}: {m.get('content','')}" for m in messages) + "\nassistant:"

    def generate_stream(self, messages: list[dict], max_tokens: int = 256, temperature: float = 0.0):
        prompt = self._format_messages(messages)
        ids = self.tok.encode(prompt, add_special_tokens=False)
        max_prompt = self.max_cache_len - 16
        if len(ids) > max_prompt:
            ids = ids[-max_prompt:]
        prompt_tokens = len(ids)

        # The GPU lock is taken per model call, not across the generator: a
        # slow or disconnected SSE client blocks inside wfile.write(), and
        # holding the lock across a yield would stall every other request (and
        # the health endpoint) for as long as that write takes.
        with self.lock, torch.no_grad():
            input_ids = torch.tensor([ids], dtype=torch.long, device="lggpu")
            cache_len = min(self.max_cache_len, prompt_tokens + max_tokens + 8)
            cache = (
                torch_lggpu.FP16StaticCache(config=self.model.config, max_cache_len=cache_len)
                if self.fp16_kv
                else StaticCache(config=self.model.config, max_cache_len=cache_len)
            )
            t_p0 = time.perf_counter()
            out = torch_lggpu.prefill_chunked(self.model, input_ids, cache, chunk_size=512)
            prefill_ms = (time.perf_counter() - t_p0) * 1e3

            def _sample(logits_1d: torch.Tensor) -> int:
                if temperature <= 1e-4:
                    return int(logits_1d.argmax().item())
                probs = torch.softmax(logits_1d.cpu() / temperature, dim=-1)
                return int(torch.multinomial(probs, 1).item())

            nxt_id = _sample(out.logits[0, -1])
            pos = prompt_tokens
            gen_ids: list[int] = []
            emitted = ""

        decode_s = 0.0
        while len(gen_ids) < max_tokens and nxt_id not in self.eos_ids:
            gen_ids.append(nxt_id)
            full = self.tok.decode(gen_ids, skip_special_tokens=True)
            if not full.endswith("\ufffd") and len(full) > len(emitted):
                delta = full[len(emitted) :]
                emitted = full
                yield {"delta": delta, "finish_reason": None, "prompt_tokens": prompt_tokens, "completion_tokens": len(gen_ids)}
            if len(gen_ids) >= max_tokens or pos >= cache_len - 1:
                break
            with self.lock, torch.no_grad():
                t_step = time.perf_counter()
                cpos = torch.tensor([pos], dtype=torch.long, device="lggpu")
                nxt_t = torch.tensor([[nxt_id]], dtype=torch.long, device="lggpu")
                out = self.model(input_ids=nxt_t, past_key_values=cache, cache_position=cpos, use_cache=True)
                nxt_id = _sample(out.logits[0, -1])
                decode_s += time.perf_counter() - t_step
                pos += 1

        # Flush any trailing text
        full = self.tok.decode(gen_ids, skip_special_tokens=True)
        if len(full) > len(emitted):
            yield {
                "delta": full[len(emitted) :],
                "finish_reason": None,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": len(gen_ids),
            }

        finish = "stop" if nxt_id in self.eos_ids else "length"
        yield {
            "delta": "",
            "finish_reason": finish,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(gen_ids),
            "prefill_ms": prefill_ms,
            "decode_tps": (len(gen_ids) / decode_s) if decode_s > 0 else 0.0,
        }


def make_handler(engine: LggpuEngine):
    class Handler(BaseHTTPRequestHandler):
        # A stalled client must not pin a worker thread (and its socket)
        # forever; StreamRequestHandler applies this to the connection.
        timeout = 30

        def log_message(self, fmt, *args):
            sys_line = f"[http] {self.address_string()} - {fmt % args}"
            print(sys_line, flush=True)

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                # vram_state() walks the C++ pool's counters; take the engine
                # lock so this GET cannot race a pack allocation.
                with engine.lock:
                    _, _, _, v_pack = torch_lggpu.vram_state()
                self._send_json(200, {"status": "ok", "model": engine.model_name, "vram_pack_mib": round(v_pack / (1 << 20), 1)})
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "torch_lggpu",
                            }
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown path {self.path}"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown path {self.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "bad Content-Length"})
                return
            if length < 0 or length > MAX_REQUEST_BYTES:
                self._send_json(
                    413,
                    {"error": f"body {length} bytes, limit {MAX_REQUEST_BYTES}"},
                )
                return
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": f"Invalid JSON: {e}"})
                return

            if not isinstance(req, dict):
                self._send_json(400, {"error": "body must be a JSON object"})
                return
            messages = req.get("messages") or []
            if not isinstance(messages, list) or not all(
                isinstance(m, dict) for m in messages
            ):
                self._send_json(400, {"error": "messages must be a list of objects"})
                return
            if not messages:
                self._send_json(400, {"error": "messages must not be empty"})
                return
            try:
                max_tokens = int(req.get("max_tokens") or 256)
                temperature = float(req.get("temperature") or 0.0)
            except (TypeError, ValueError):
                self._send_json(400, {"error": "max_tokens and temperature must be numbers"})
                return
            # A zero/negative cache_len used to reach StaticCache; a NaN or
            # negative temperature reached multinomial.
            max_tokens = max(1, min(max_tokens, engine.max_cache_len - 32))
            if not (temperature >= 0.0):
                temperature = 0.0
            stream = bool(req.get("stream", False))
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if stream:
                # Start generating BEFORE the 200: an empty prompt or an OOM in
                # prefill then still has a status code to report, instead of a
                # half-written SSE stream that ends without data.
                gen = engine.generate_stream(
                    messages, max_tokens=max_tokens, temperature=temperature)
                try:
                    first = next(gen)
                except StopIteration:
                    first = None
                except Exception as exc:
                    self._send_json(400, {"error": f"generation failed: {exc}"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                def _events():
                    if first is not None:
                        yield first
                    yield from gen

                for ev in _events():
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": engine.model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": ev["delta"]} if ev["delta"] else {},
                                "finish_reason": ev["finish_reason"],
                            }
                        ],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                parts: list[str] = []
                last_ev = {}
                for ev in engine.generate_stream(messages, max_tokens=max_tokens, temperature=temperature):
                    if ev["delta"]:
                        parts.append(ev["delta"])
                    last_ev = ev
                resp = {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": engine.model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "".join(parts)},
                            "finish_reason": last_ev.get("finish_reason", "stop"),
                        }
                    ],
                    "usage": {
                        "prompt_tokens": last_ev.get("prompt_tokens", 0),
                        "completion_tokens": last_ev.get("completion_tokens", 0),
                        "total_tokens": last_ev.get("prompt_tokens", 0) + last_ev.get("completion_tokens", 0),
                    },
                    "lggpu_stats": {
                        "prefill_ms": round(last_ev.get("prefill_ms", 0.0), 1),
                        "decode_tps": round(last_ev.get("decode_tps", 0.0), 2),
                    },
                }
                self._send_json(200, resp)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="OpenAI-compatible HTTP server on LG200 (torch_lggpu)")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--cache-path", default=None, help="Optional pre-quantized safetensors cache (~2s startup)")
    ap.add_argument("--quant", default="int4", choices=["int4", "int8"])
    ap.add_argument("--fp16-kv", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-cache-len", type=int, default=8192)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address; use 0.0.0.0 --host to expose it (there is no auth)")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    model_name = args.model_name or os.path.basename(os.path.normpath(args.model_dir))
    engine = LggpuEngine(
        model_dir=args.model_dir,
        model_name=model_name,
        quant=args.quant,
        cache_path=args.cache_path,
        fp16_kv=args.fp16_kv,
        max_cache_len=args.max_cache_len,
        mma_prefill=True,
        enable_thinking=args.thinking,
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[server] listening on http://{args.host}:{args.port}/v1 (model={model_name})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    main()
