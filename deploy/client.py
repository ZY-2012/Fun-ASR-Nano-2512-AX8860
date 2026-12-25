#!/usr/bin/env python3
"""Pure stdlib HTTP client for Fun-ASR-Nano-2512 llama-server (/v1/chat/completions)."""
import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path


def post_chat(url: str, audio_path: Path, prompt: str, max_tokens: int):
    b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    fmt = audio_path.suffix.lstrip(".").lower() or "mp3"
    payload = {
        "model": "fun-asr-nano-2512",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "input_audio", "input_audio": {"data": b64, "format": fmt}},
                ],
            },
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    text = body["choices"][0]["message"]["content"].strip()
    return text, dt, body.get("timings", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--prompt", default="语音转写：")
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()
    text, dt, timings = post_chat(args.url, args.audio, args.prompt, args.max_tokens)
    print(f"[{args.audio.name}] ({dt*1000:.1f} ms) {text}")
    if timings:
        print(f"  timings: {json.dumps(timings, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
