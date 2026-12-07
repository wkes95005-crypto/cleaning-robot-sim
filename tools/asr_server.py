"""Cross-platform local speech-to-text service for the robot fleet.

Auto-selects the best installed local Whisper backend:
1. mlx-whisper     (Apple Silicon macOS GPU)
2. faster-whisper  (Linux / Windows NVIDIA CUDA or multi-core CPU)
3. openai-whisper  (PyTorch fallback)

Also exposes `POST /prompt` so newly created custom zones on the dashboard are dynamically added
to Whisper's initial prompt for accurate spelling.

    .venv-asr/bin/python tools/asr_server.py [--model mlx-community/whisper-large-v3-turbo] [--port 8791]

Endpoints:
    POST /transcribe   body: audio bytes (webm/opus, wav, ...) -> {"text", "ms", "seconds", "backend"}
    POST /prompt       body: {"zones": ["生鮮區", "臨時特賣攤", ...]} -> {"ok": true, "prompt": "..."}
    GET  /health       -> {"ok": true, "model": "...", "backend": "..."}
"""
import argparse
import json
import os
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.world import ZONES  # noqa: E402

RATE = 16000


def build_prompt(zones):
    return "賣場清潔機器人指令：" + "、".join(zones) + "、掃地、拖地、紙箱、推車、電線、充電、禁區、取消、查詢狀態。"


def decode(data):
    """Any audio bytes -> 16 kHz mono float32, via ffmpeg."""
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1",
                          "-ar", str(RATE), "pipe:1"], input=data, capture_output=True, check=True)
    return np.frombuffer(out.stdout, np.float32)


def load_backend(model_name, forced="auto"):
    """Detect and initialize the best available local Whisper backend."""
    # Map HF mlx repo names to standard faster-whisper / openai-whisper model aliases when needed
    std_model = model_name.rsplit("/", 1)[-1].replace("whisper-", "").replace("-mlx", "") or "small"

    if forced in ("auto", "mlx"):
        try:
            import mlx_whisper

            def run_mlx(audio, prompt):
                r = mlx_whisper.transcribe(audio, path_or_hf_repo=model_name, language="zh",
                                           initial_prompt=prompt, condition_on_previous_text=False, temperature=0.0)
                keep = [s["text"] for s in r["segments"]
                        if s["compression_ratio"] < 2.0
                        and not (s["no_speech_prob"] > 0.5 and s["avg_logprob"] < -0.8)]
                return "".join(keep).strip()

            return "mlx-whisper", model_name, run_mlx
        except ImportError:
            if forced == "mlx":
                raise

    if forced in ("auto", "faster"):
        try:
            from faster_whisper import WhisperModel
            device = "cpu"
            compute = "int8"
            try:
                import torch
                if torch.cuda.is_available():
                    device, compute = "cuda", "float16"
            except ImportError:
                pass
            fw = WhisperModel(std_model, device=device, compute_type=compute)

            def run_faster(audio, prompt):
                segs, _ = fw.transcribe(audio, language="zh", initial_prompt=prompt,
                                        condition_on_previous_text=False, temperature=0.0, vad_filter=True)
                keep = [s.text for s in segs
                        if (s.compression_ratio or 0) < 2.0
                        and not ((s.no_speech_prob or 0) > 0.5 and (s.avg_logprob or 0) < -0.8)]
                return "".join(keep).strip()

            return f"faster-whisper({device})", std_model, run_faster
        except ImportError:
            if forced == "faster":
                raise

    if forced in ("auto", "openai"):
        try:
            import whisper
            ow = whisper.load_model(std_model)

            def run_openai(audio, prompt):
                r = ow.transcribe(audio, language="zh", initial_prompt=prompt,
                                  condition_on_previous_text=False, temperature=0.0)
                keep = [s["text"] for s in r.get("segments", [])
                        if s.get("compression_ratio", 0) < 2.0
                        and not (s.get("no_speech_prob", 0) > 0.5 and s.get("avg_logprob", 0) < -0.8)]
                return "".join(keep).strip()

            return "openai-whisper", std_model, run_openai
        except ImportError:
            if forced == "openai":
                raise

    raise RuntimeError("No Whisper backend installed. Install mlx-whisper (macOS) or faster-whisper (Linux/Windows).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/whisper-large-v3-turbo")
    ap.add_argument("--backend", default="auto", choices=["auto", "mlx", "faster", "openai"])
    ap.add_argument("--port", type=int, default=8791)
    args = ap.parse_args()

    state = {"prompt": build_prompt(list(ZONES)), "zones": list(ZONES)}
    t0 = time.time()
    backend_name, loaded_model, run_fn = load_backend(args.model, args.backend)
    # Warm up on short noise
    run_fn(np.random.default_rng(0).normal(0, 0.05, RATE).astype(np.float32), state["prompt"])
    print(f"[asr] {backend_name} ({loaded_model}) ready in {time.time() - t0:.1f} s on http://127.0.0.1:{args.port}",
          flush=True)
    gpu = Lock()

    def transcribe(audio):
        seconds = len(audio) / RATE
        if seconds < 0.3 or float(np.sqrt(np.mean(audio ** 2))) < 0.003:
            return "", seconds
        text = run_fn(audio, state["prompt"])
        if "指令：" in text or text.count("、") > 8:
            text = ""
        return text, seconds

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self._json({"ok": True, "model": loaded_model, "backend": backend_name, "zones": state["zones"]})
            self._json({"ok": False}, 404)

        def do_POST(self):
            if self.path == "/prompt":
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(n) or b"{}")
                    zones = list(dict.fromkeys([*ZONES, *(body.get("zones") or ())]))
                    state["zones"] = zones
                    state["prompt"] = build_prompt(zones)
                    return self._json({"ok": True, "prompt": state["prompt"], "zones": zones})
                except ValueError:
                    return self._json({"ok": False, "error": "invalid json"}, 400)
            if self.path != "/transcribe":
                return self._json({"ok": False}, 404)
            data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            t = time.perf_counter()
            try:
                audio = decode(data)
                with gpu:
                    text, seconds = transcribe(audio)
            except subprocess.CalledProcessError:
                return self._json({"ok": False, "error": "unreadable audio"}, 400)
            ms = round((time.perf_counter() - t) * 1000)
            print(f"[asr] {seconds:.1f} s audio -> {ms} ms ({backend_name}): {text}", flush=True)
            self._json({"ok": True, "text": text, "ms": ms, "seconds": round(seconds, 2), "backend": backend_name})

    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
