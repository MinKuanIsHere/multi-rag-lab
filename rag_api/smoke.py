"""Live checks against the real gateway. Run inside docker: python -m rag_api.smoke"""
import asyncio
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .gateway import Gateway, image_data_url

TAGS = {"method": "none", "stage": "smoke", "case": 0}


def square(color: str, tmp: Path) -> dict:
    path = tmp / f"{color}.png"
    Image.new("RGB", (64, 64), color).save(path)
    return {"type": "image_url", "image_url": {"url": image_data_url(path)}}


async def main() -> int:
    gw, failed = Gateway.default(), 0

    def report(name: str, ok: bool, detail: str) -> None:
        nonlocal failed
        failed += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    with tempfile.TemporaryDirectory() as d:
        red, blue = square("red", Path(d)), square("blue", Path(d))

        try:
            msg = [{"role": "user", "content": [{"type": "text", "text": "What color is this image? One word."}, red]}]
            text, usage = await gw.chat(msg, alias="gen", tags={**TAGS, "stage": "generate"})
            report("gen reads image, thinking off", "red" in text.lower() and "<think" not in text,
                   f"{text!r} {usage}")
        except Exception as e:
            report("gen reads image, thinking off", False, repr(e)[:300])

        try:
            texts, _ = await gw.embed_text(["a solid red square"], tags=TAGS)
            report("text-embed", texts.shape[1] == 1024, f"dim={texts.shape[1]}")
        except Exception as e:
            report("text-embed", False, repr(e)[:300])

        try:
            words = [[{"type": "text", "text": "a solid red square"}], [{"type": "text", "text": "a solid blue square"}]]
            w, _ = await gw.embed_multimodal(words, tags=TAGS)
            q, usage = await gw.embed_multimodal([[{"type": "text", "text": "find this figure"}, red],
                                                  [{"type": "text", "text": "find this figure"}, blue]], tags=TAGS)
            red_ok = float(q[0] @ w[0]) > float(q[0] @ w[1])
            blue_ok = float(q[1] @ w[1]) > float(q[1] @ w[0])
            report("img-embed text+image reads the image", q.shape[1] == 1024 and red_ok and blue_ok,
                   f"dim={q.shape[1]} red->red {q[0] @ w[0]:.3f} red->blue {q[0] @ w[1]:.3f} {usage}")
        except Exception as e:
            report("img-embed text+image reads the image", False, repr(e)[:300])

        try:
            text, usage = await gw.chat([{"role": "user", "content": "Reply with OK."}], alias="judge", tags=TAGS)
            report("judge", bool(text.strip()), f"{text.strip()[:40]!r} {usage}")
        except Exception as e:
            report("judge", False, repr(e)[:300])

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
