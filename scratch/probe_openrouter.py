"""Throwaway probe: which request shape makes OpenRouter's multimodal embedding models really read an image?
Run: set -a; . ./.env; set +a; python3 scratch/probe_openrouter.py

Proof the image was read (not its base64 text): a red-square image must sit closer to the text
"a solid red square" than to "a solid blue square", and the blue image the other way round.
"""
import base64, json, os, struct, time, urllib.request, zlib

URL = "https://openrouter.ai/api/v1/embeddings"
KEY = os.environ["OPENROUTER_API_KEY"]
MODELS = ["mongodb/voyage-multimodal-3.5", "nvidia/nemotron-3.5-embed-1b:free"]


def png_square(rgb, n=64):
    raw = b"".join(b"\x00" + bytes(rgb) * n for _ in range(n))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


RED, BLUE = png_square((255, 0, 0)), png_square((0, 0, 255))

SHAPES = {  # name -> how one image becomes one `input` item
    "image_url part": lambda img: {"content": [{"type": "image_url", "image_url": {"url": img}}]},
    "bare image_url": lambda img: {"type": "image_url", "image_url": {"url": img}},
    "voyage native": lambda img: {"content": [{"type": "image_base64", "image_base64": img}]},
}


def embed(model, inputs):
    body = json.dumps({"model": model, "input": inputs}).encode()
    req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            res = json.load(r)
        return [d["embedding"] for d in res["data"]], res.get("usage"), time.time() - t
    except urllib.error.HTTPError as e:
        return None, e.read().decode()[:250], time.time() - t
    except Exception as e:
        return None, repr(e)[:250], time.time() - t


def cos(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / ((sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5))


for model in MODELS:
    texts, info, dt = embed(model, ["a solid red square", "a solid blue square"])
    if texts is None:
        print(f"[FAIL] {model} text ({dt:.1f}s): {info}")
        continue
    print(f"[OK ] {model} text ({dt:.1f}s): dim={len(texts[0])} usage={info}")
    for name, shape in SHAPES.items():
        imgs, info, dt = embed(model, [shape(RED), shape(BLUE)])
        if imgs is None:
            print(f"  [FAIL] {name} ({dt:.1f}s): {info}")
            continue
        red_ok = cos(imgs[0], texts[0]) > cos(imgs[0], texts[1])
        blue_ok = cos(imgs[1], texts[1]) > cos(imgs[1], texts[0])
        verdict = "READS IMAGE" if red_ok and blue_ok else "NOT PROVEN (maybe embedded as text)"
        print(f"  [{'OK ' if red_ok and blue_ok else '?? '}] {name} ({dt:.1f}s): {verdict} usage={info} "
              f"red->red {cos(imgs[0], texts[0]):.3f} red->blue {cos(imgs[0], texts[1]):.3f}")
