"""Throwaway probe: can Qwen4-35B-A3B read images, and can its reasoning be switched off?
Run: set -a; . ./.env; set +a; python3 scratch/probe_qwen.py
"""
import base64, json, os, struct, time, urllib.request, zlib

BASE = os.environ["LLM_API_BASE"].rstrip("/")
KEY = os.environ["LLM_API_KEY"]


def png_red_square(n=64):
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * n for _ in range(n))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def post(body):
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r), time.time() - t
    except urllib.error.HTTPError as e:
        return {"error": e.code, "body": e.read().decode()[:300]}, time.time() - t
    except Exception as e:
        return {"error": repr(e)[:300]}, time.time() - t


IMG = "data:image/png;base64," + base64.b64encode(png_red_square()).decode()
MSG = [{"role": "user", "content": [{"type": "text", "text": "What color is this image? One word."},
                                    {"type": "image_url", "image_url": {"url": IMG}}]}]

for label, extra in [("thinking on ", {}),
                     ("thinking off", {"chat_template_kwargs": {"enable_thinking": False}})]:
    res, dt = post({"model": "Qwen4-35B-A3B", "max_tokens": 1024, "temperature": 0, "messages": MSG, **extra})
    if "choices" not in res:
        print(f"[FAIL] {label} ({dt:.1f}s): {json.dumps(res)[:300]}")
        continue
    m = res["choices"][0]["message"]
    print(f"[{'OK ' if m.get('content') else 'FAIL'}] {label} ({dt:.1f}s): answer={(m.get('content') or '').strip()!r} "
          f"reasoning_chars={len(m.get('reasoning_content') or '')} usage={res.get('usage')}")
