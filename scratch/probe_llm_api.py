"""Throwaway probe: does any embedding model on the LLM API accept images?
Run: set -a; . ./.env; set +a; python3 scratch/probe_llm_api.py
"""
import base64, json, os, struct, time, urllib.request, zlib

BASE = os.environ["LLM_API_BASE"].rstrip("/")
KEY = os.environ["LLM_API_KEY"]


def png_red_square(n=64):
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * n for _ in range(n))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


IMG = "data:image/png;base64," + base64.b64encode(png_red_square()).decode()


def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r), time.time() - t
    except urllib.error.HTTPError as e:
        return {"error": e.code, "body": e.read().decode()[:300]}, time.time() - t
    except Exception as e:
        return {"error": repr(e)[:300]}, time.time() - t


# A 200 reply is not proof: a text-only server may embed the data-URL string as text (high token count).
SHAPES = {
    "input=[data-url]": lambda m: {"model": m, "input": [IMG]},
    "input=[{image}]": lambda m: {"model": m, "input": [{"image": IMG}]},
    "input=[{type:image_url}]": lambda m: {"model": m, "input": [{"type": "image_url", "image_url": {"url": IMG}}]},
}
for model in ["jina-embeddings-v4-vllm-code", "embeddinggemma-2", "embeddinggemma-300m"]:
    res, dt = post("/embeddings", {"model": model, "input": ["architecture diagram"]})
    print(f"[{'OK ' if 'data' in res else 'FAIL'}] {model} text ({dt:.1f}s)"
          + (f": dim={len(res['data'][0]['embedding'])}" if "data" in res else f": {json.dumps(res)[:200]}"))
    for name, body in SHAPES.items():
        res, dt = post("/embeddings", body(model))
        if "data" in res:
            print(f"[OK?] {model} image {name} ({dt:.1f}s): dim={len(res['data'][0]['embedding'])} "
                  f"usage={res.get('usage')}  <- check tokens: a 64x64 image read as text gives ~100+ tokens of base64")
        else:
            print(f"[FAIL] {model} image {name} ({dt:.1f}s): {json.dumps(res)[:200]}")
