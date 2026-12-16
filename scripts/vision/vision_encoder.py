#!/usr/bin/env python3
"""DeepSeek-V4.1 vision encoder sidecar (ViT + 3x3 aligner -> BF16 embedding rows).

Adapted from MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks (Apache-2.0, commit f0e2a372bf),
originally derived from MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks. Uses DeepSeek's MIT
reference modules (`inference/vision.py`, `inference/image_processor.py`) so preprocessing, 2D
RoPE, 3x3 aligner downsampling, and the span layout match the checkpoint:

    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]

Changes relative to upstream:
  - Image-only protocol (video extraction subprocess removed).
  - Accepts only inline base64 payloads (`data`, `source.data`, or `data:*;base64,*`); TensorFold's
    HTTP server handles remote URL fetching and SSRF validation before calling this sidecar.
  - Reads `vision_config` from `<model>/config.json` when present (falling back to `inference/config.json`)
    and falls back to `<model>/native.safetensors` when `model.safetensors.index.json` is absent.
  - Runs `measure()` on CPU and caps per-image `vision_max_n_token` to the remaining request budget
    so `detail: "low"` and large multi-image batches resize cleanly.
  - Retains the f0e2a372bf UMA memory fix (deletes per-image intermediates and runs
    `gc.collect()` + `torch.cuda.empty_cache()` in `finally:`) and pins all CUDA work to one
    persistent worker thread so ephemeral TCP handler threads do not accumulate cuBLAS workspaces.
  - Supports `--device` and client socket timeouts; bind `--host` to the worker link IP for
    `VISION_ON_WORKER=1`.

Protocol (TCP, little-endian framing):
  request = u32 len, JSON {"images": [{"data": "<b64>"}, ...], "max_rows": N}
  reply   = u32 len, JSON {"ok": bool, "error"?: str, "code"?: str, "images"?: [{rows, hash, grid, ms, bytes}]},
            u64 len, concatenated BF16 [rows, dim] bytes in image order.
"""

import argparse
import base64
import binascii
import gc
import hashlib
import json
import os
import socketserver
import struct
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = 40_000_000
DEFAULT_CACHE_ENTRIES = 128
DEFAULT_CACHE_MIB = 1024


def _env_cache_int(parser: argparse.ArgumentParser, name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        parser.error(f"invalid {name}: expected a non-negative integer")
    if val < 0:
        parser.error(f"invalid {name}: expected a non-negative integer")
    return val


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="DeepSeek-V4.1 vision encoder sidecar")
    p.add_argument("--model", default="/model", help="Path to the DeepSeek-V4.1 checkpoint directory")
    p.add_argument("--host", default="127.0.0.1", help="Bind address (use worker link IP for VISION_ON_WORKER=1)")
    p.add_argument("--port", type=int, default=18950, help="TCP listen port")
    p.add_argument("--device", default="cuda", help="Torch device (default: cuda)")
    p.add_argument("--max-images", type=int, default=50, help="Max images per RPC request")
    p.add_argument("--max-rows", type=int, default=40000, help="Max total visual rows per RPC request")
    p.add_argument("--max-bytes", type=int, default=32 << 20, help="Max decoded bytes per image")
    p.add_argument("--idle-unload-s", type=float, default=0, help="Unload weights after N idle seconds (0: keep)")
    p.add_argument(
        "--cache-entries",
        type=int,
        default=None,
        help=f"Max encoded images kept in LRU cache (0: disable; default: {DEFAULT_CACHE_ENTRIES}, env: TF_VISION_CACHE_ENTRIES)",
    )
    p.add_argument(
        "--cache-mib",
        type=int,
        default=None,
        help=f"Max total BF16 MiB kept in LRU cache (0: disable; default: {DEFAULT_CACHE_MIB}, env: TF_VISION_CACHE_MIB)",
    )
    p.add_argument("--preload", action="store_true", help="Load weights before accepting connections")
    args = p.parse_args(argv)
    if args.cache_entries is None:
        args.cache_entries = _env_cache_int(p, "TF_VISION_CACHE_ENTRIES", DEFAULT_CACHE_ENTRIES)
    if args.cache_mib is None:
        args.cache_mib = _env_cache_int(p, "TF_VISION_CACHE_MIB", DEFAULT_CACHE_MIB)
    return args


def load_vision_args(model_dir: str, inf_dir: str) -> SimpleNamespace:
    fallback = os.path.join(inf_dir, "config.json")
    if os.path.isfile(fallback):
        with open(fallback, encoding="utf-8") as fh:
            cfg = json.load(fh)
    else:
        cfg = {}
    hf_path = os.path.join(model_dir, "config.json")
    if os.path.isfile(hf_path):
        with open(hf_path, encoding="utf-8") as fh:
            hf = json.load(fh)
        vc = hf.get("vision_config") or {}
        tc = hf.get("text_config") or {}
        mapping = {
            "num_hidden_layers": "vision_n_layers",
            "hidden_size": "vision_dim",
            "num_attention_heads": "vision_n_heads",
            "intermediate_size": "vision_inter_dim",
            "patch_size": "vision_patch_size",
            "rope_theta": "vision_rope_theta",
            "downsample_ratio": "vision_downsample_ratio",
            "max_image_tokens": "vision_max_n_token",
            "min_pixels": "vision_min_pixels",
            "max_wh_ratio": "vision_max_wh_ratio",
        }
        for src, dst in mapping.items():
            if src in vc:
                cfg[dst] = vc[src]
        if "hidden_size" in tc:
            cfg["dim"] = tc["hidden_size"]
        if "image_token_id" in hf:
            cfg["image_token_id"] = hf["image_token_id"]
    ns = SimpleNamespace(**cfg)
    if getattr(ns, "vision_n_layers", 0) <= 0:
        raise ValueError("vision_config has vision_n_layers <= 0")
    return ns


def decode_image_bytes(record: dict, max_bytes: int) -> bytes:
    if not isinstance(record, dict):
        raise ValueError("image record must be a JSON object")
    b64 = None
    data = record.get("data")
    if isinstance(data, (bytes, bytearray)):
        raw = bytes(data)
        if len(raw) == 0 or len(raw) > max_bytes:
            raise ValueError(f"image must be between 1 and {max_bytes} bytes")
        return raw
    if isinstance(data, str):
        b64 = data
    elif isinstance(record.get("source"), dict) and isinstance(record["source"].get("data"), str):
        b64 = record["source"]["data"]
    elif isinstance(record.get("url"), str):
        url = record["url"]
        if not url.lower().startswith("data:"):
            raise ValueError("sidecar accepts inline base64 payloads only; pass URLs through the HTTP server")
        header, sep, payload = url.partition(",")
        if not sep or ";base64" not in header.lower():
            raise ValueError("data URL must use base64 encoding")
        b64 = payload
    else:
        raise ValueError("image record must contain base64 'data' or a base64 data URL")

    if len(b64) > 4 * ((max_bytes + 2) // 3) + 64:
        raise ValueError(f"image exceeds {max_bytes} bytes")
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64 image payload") from exc
    if len(raw) == 0 or len(raw) > max_bytes:
        raise ValueError(f"image must be between 1 and {max_bytes} bytes")
    return raw


class TooManyRows(ValueError):
    """Total rows across the request's images exceed the configured cap."""


def row_limit(req: dict, default_max: int) -> int:
    limit = default_max
    asked = req.get("max_rows")
    if isinstance(asked, int) and not isinstance(asked, bool) and asked > 0:
        limit = min(limit, asked)
    return limit


def recv_exact(sock, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return bytes(buf)


def log(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


class EncoderService:
    def __init__(self, opts, vision_args, ip_mod, vit_cls, aligner_cls, sdpa_ref: bool = False):
        self.opts = opts
        self.args = vision_args
        self.ip = ip_mod
        self.vit_cls = vit_cls
        self.aligner_cls = aligner_cls
        self.sdpa_ref = sdpa_ref
        self.device = torch.device(opts.device)
        self.is_cuda = self.device.type == "cuda"
        self.model = None
        # Keep every CUDA/cuBLAS call on one persistent OS thread; ephemeral ThreadingMixIn
        # worker threads otherwise retain per-thread cuBLAS workspaces across concurrent requests.
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-gpu")
        # Bounded in-memory LRU cache, accessed exclusively on the single persistent worker thread.
        entries = getattr(opts, "cache_entries", DEFAULT_CACHE_ENTRIES)
        mib = getattr(opts, "cache_mib", DEFAULT_CACHE_MIB)
        self.cache_max_entries = max(0, int(DEFAULT_CACHE_ENTRIES if entries is None else entries))
        self.cache_max_bytes = max(0, int(DEFAULT_CACHE_MIB if mib is None else mib)) << 20
        self._cache: OrderedDict[tuple[bytes, int, bool], tuple[int, list[int], int, bytes]] = OrderedDict()
        self._cache_bytes = 0
        self.last = time.time()

    def _empty_cache(self) -> None:
        if self.is_cuda and torch.cuda.is_available():
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    def load(self):
        if self.model is not None:
            return self.model
        from safetensors import safe_open

        t0 = time.time()
        idx_path = os.path.join(self.opts.model, "model.safetensors.index.json")
        sd = {}
        if os.path.isfile(idx_path):
            with open(idx_path, encoding="utf-8") as fh:
                wm = json.load(fh)["weight_map"]
            want = [k for k in wm if k.startswith(("vision.", "aligner.", "image_"))]
            for fname in sorted({wm[k] for k in want}):
                with safe_open(os.path.join(self.opts.model, fname), framework="pt", device="cpu") as h:
                    for k in want:
                        if wm[k] == fname:
                            sd[k] = h.get_tensor(k)
        else:
            native = os.path.join(self.opts.model, "native.safetensors")
            with safe_open(native, framework="pt", device="cpu") as h:
                for k in h.keys():
                    if k.startswith(("vision.", "aligner.", "image_")):
                        sd[k] = h.get_tensor(k)

        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device(self.device):
                vit = self.vit_cls(self.args)
                aligner = self.aligner_cls(self.args)
        finally:
            torch.set_default_dtype(prev_dtype)
        vit.load_state_dict({k[len("vision."):]: v for k, v in sd.items() if k.startswith("vision.")}, strict=True)
        aligner.load_state_dict({k[len("aligner."):]: v for k, v in sd.items() if k.startswith("aligner.")}, strict=True)
        vit.eval()
        aligner.eval()
        delim = {k: sd[k].to(self.device, torch.bfloat16) for k in ("image_start", "image_newline", "image_end")}
        count = len(sd)
        del sd
        gc.collect()
        self._empty_cache()
        self.model = (vit, aligner, delim)
        alloc = torch.cuda.memory_allocated(self.device) / 2**30 if self.is_cuda else 0.0
        log(f"loaded {count} tensors onto {self.device} in {time.time() - t0:.1f}s (cuda allocated {alloc:.2f} GiB)")
        return self.model

    @torch.inference_mode()
    def measure(self, raw: bytes, max_n_token: int):
        img_args = self.args
        capped = min(self.args.vision_max_n_token, max_n_token)
        if capped < self.args.vision_max_n_token:
            if capped < 4:
                raise TooManyRows("visual-token budget too small for an image (minimum 4 rows)")
            img_args = SimpleNamespace(**{**vars(self.args), "vision_max_n_token": capped})
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = self.ip.load_image({"data": raw}, img_args)
        types = self.ip.image_token_types(n_llm_h, n_llm_w)
        return patches, types, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)

    @torch.inference_mode()
    def encode(self, patches, types, grid):
        vit, aligner, delim = self.load()
        n_vit_h, n_vit_w, n_llm_h, n_llm_w = grid
        with torch.device(self.device):
            feats = aligner(vit(patches.to(self.device), n_vit_h, n_vit_w), n_vit_h, n_vit_w)
            t = types.to(self.device)
            span = torch.empty((t.numel(), feats.shape[1]), dtype=torch.bfloat16, device=self.device)
            span[t == self.ip.IMAGE_START] = delim["image_start"]
            span[t == self.ip.IMAGE_END] = delim["image_end"]
            span[t == self.ip.IMAGE_NEW_LINE] = delim["image_newline"]
            span[t == self.ip.IMAGE] = feats.to(torch.bfloat16)
        del feats, t
        return span, grid

    def _cache_put(self, key: tuple[bytes, int, bool], rows: int, grid_list: list[int], img_hash: int, blob: bytes) -> None:
        if self.cache_max_entries <= 0 or self.cache_max_bytes <= 0 or len(blob) > self.cache_max_bytes:
            return
        old = self._cache.pop(key, None)
        if old is not None:
            self._cache_bytes -= len(old[3])
        self._cache[key] = (rows, grid_list, img_hash, blob)
        self._cache_bytes += len(blob)
        while len(self._cache) > self.cache_max_entries or self._cache_bytes > self.cache_max_bytes:
            _, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= len(evicted[3])

    def _handle_request_on_worker(self, req: dict):
        recs = req.get("images") or []
        if not isinstance(recs, list) or not 1 <= len(recs) <= self.opts.max_images:
            raise ValueError(f"between 1 and {self.opts.max_images} images per request")
        limit = row_limit(req, self.opts.max_rows)
        total = 0
        out, blobs = [], []
        encoded_any = False
        try:
            for k, rec in enumerate(recs, 1):
                t0 = time.time()
                raw = decode_image_bytes(rec, self.opts.max_bytes)
                remaining = limit - total
                capped = min(self.args.vision_max_n_token, remaining)
                raw_digest = hashlib.sha256(raw).digest()
                cache_key = (raw_digest, capped, self.sdpa_ref)
                cached = self._cache.get(cache_key) if self.cache_max_entries > 0 and self.cache_max_bytes > 0 else None
                if cached is not None:
                    rows, grid_list, img_hash, blob = cached
                    total += rows
                    if total > limit:
                        raise TooManyRows(
                            f"at most {limit} image tokens per request; first {k} of {len(recs)} images take {total}"
                        )
                    self._cache.move_to_end(cache_key)
                    ms = 1e3 * (time.time() - t0)
                    blobs.append(blob)
                    out.append(
                        {
                            "rows": rows,
                            "hash": img_hash,
                            "grid": list(grid_list),
                            "ms": round(ms, 1),
                            "bytes": len(raw),
                        }
                    )
                    log(
                        f"image {len(raw)} B -> {grid_list[2]}x{grid_list[3]} ({rows} rows) "
                        f"cache HIT in {ms:.1f} ms ({len(self._cache)}/{self.cache_max_entries}, {self._cache_bytes / 2**20:.1f} MiB)"
                    )
                    continue
                encoded_any = True
                patches, types, grid = self.measure(raw, remaining)
                rows = int(types.numel())
                total += rows
                if total > limit:
                    del patches, types
                    raise TooManyRows(
                        f"at most {limit} image tokens per request; first {k} of {len(recs)} images take {total}"
                    )
                span, grid = self.encode(patches, types, grid)
                if self.is_cuda:
                    torch.cuda.synchronize(self.device)
                blob = span.view(torch.int16).cpu().numpy().tobytes()
                del patches, types, span
                id_hash = hashlib.sha256()
                id_hash.update(b"tf-dsv41-img-v1")
                id_hash.update(struct.pack("<4IIB", grid[0], grid[1], grid[2], grid[3], rows, int(self.sdpa_ref)))
                id_hash.update(raw_digest)
                id_hash.update(blob)
                img_hash = int.from_bytes(id_hash.digest()[:8], "little")
                grid_list = list(grid)
                self._cache_put(cache_key, rows, grid_list, img_hash, blob)
                ms = 1e3 * (time.time() - t0)
                blobs.append(blob)
                out.append(
                    {
                        "rows": rows,
                        "hash": img_hash,
                        "grid": grid_list,
                        "ms": round(ms, 1),
                        "bytes": len(raw),
                    }
                )
                log(
                    f"image {len(raw)} B -> {grid[2]}x{grid[3]} ({rows} rows) "
                    f"cache MISS in {ms:.0f} ms ({len(self._cache)}/{self.cache_max_entries}, {self._cache_bytes / 2**20:.1f} MiB)"
                )
        finally:
            if encoded_any:
                gc.collect()
                self._empty_cache()
        self.last = time.time()
        return out, b"".join(blobs)

    def handle_request(self, req: dict):
        return self.worker.submit(self._handle_request_on_worker, req).result()

    def _maybe_unload_on_worker(self) -> None:
        if self.model is not None and time.time() - self.last > self.opts.idle_unload_s:
            self.model = None
            gc.collect()
            self._empty_cache()
            log("idle: vision weights unloaded")

    def maybe_unload(self) -> None:
        if self.opts.idle_unload_s <= 0:
            return
        self.worker.submit(self._maybe_unload_on_worker).result()

    def preload(self) -> None:
        self.worker.submit(self.load).result()

    def close(self) -> None:
        self.worker.shutdown(wait=True, cancel_futures=True)


def install_flash_sdpa_shim(vision_mod) -> None:
    import torch.nn.functional as F

    class _FShim:
        def __getattr__(self, name):
            return getattr(F, name)

        @staticmethod
        def scaled_dot_product_attention(q, k, v, *args, **kwargs):
            if q.dim() == 3:
                return F.scaled_dot_product_attention(
                    q.unsqueeze(0).contiguous(),
                    k.unsqueeze(0).contiguous(),
                    v.unsqueeze(0).contiguous(),
                    *args,
                    **kwargs,
                )[0]
            return F.scaled_dot_product_attention(q, k, v, *args, **kwargs)

    vision_mod.F = _FShim()


class _Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main(argv=None) -> int:
    opts = parse_args(argv)
    inf_dir = os.path.join(opts.model, "inference")
    if not os.path.isdir(inf_dir):
        inf_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inference")
    sys.path.insert(0, inf_dir)
    import image_processor as ip_mod  # noqa: E402
    import vision as vision_mod  # noqa: E402

    sdpa_ref = os.environ.get("VISION_SDPA_REF", "0") == "1"
    if not sdpa_ref:
        install_flash_sdpa_shim(vision_mod)

    vision_args = load_vision_args(opts.model, inf_dir)
    svc = EncoderService(opts, vision_args, ip_mod, vision_mod.ViT, vision_mod.Aligner, sdpa_ref=sdpa_ref)
    if opts.preload or os.environ.get("VISION_PRELOAD", "0") == "1":
        svc.preload()

    stop_ev = threading.Event()

    def unloader():
        while not stop_ev.wait(30.0):
            try:
                svc.maybe_unload()
            except RuntimeError:
                break

    if opts.idle_unload_s > 0:
        threading.Thread(target=unloader, daemon=True).start()

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            sock = self.request
            sock.settimeout(60.0)
            while True:
                try:
                    (n,) = struct.unpack("<I", recv_exact(sock, 4))
                except (ConnectionError, OSError):
                    return
                if n == 0 or n > (256 << 20):
                    return
                try:
                    req = json.loads(recv_exact(sock, n))
                    if not isinstance(req, dict) or "images" not in req:
                        raise ValueError("request must be a JSON object with an 'images' list")
                    imgs, data = svc.handle_request(req)
                    hdr = {"ok": True, "images": imgs}
                except Exception as exc:  # noqa: BLE001
                    log("error:", repr(exc))
                    hdr, data = {"ok": False, "error": str(exc)[:500]}, b""
                    if isinstance(exc, TooManyRows):
                        hdr["code"] = "too_many_rows"
                payload = json.dumps(hdr).encode()
                try:
                    sock.sendall(struct.pack("<I", len(payload)) + payload + struct.pack("<Q", len(data)) + data)
                except OSError:
                    return

    try:
        with _Server((opts.host, opts.port), Handler) as srv:
            log(
                f"listening on {opts.host}:{opts.port} (device={opts.device}, max_images={opts.max_images}, "
                f"max_rows={opts.max_rows}, cache={svc.cache_max_entries} entries/{svc.cache_max_bytes >> 20} MiB)"
            )
            srv.serve_forever()
    finally:
        stop_ev.set()
        svc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
