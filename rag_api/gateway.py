"""Every model call goes through here, so tags, temperature and thinking-off are applied in one place."""
import base64
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator

import numpy as np
from openai import AsyncOpenAI
from PIL import Image

from . import config
from .models import model_specs

Tags = dict


@dataclass
class Usage:
    tokens_in: int = 0
    tokens_out: int = 0
    calls: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.tokens_in + other.tokens_in, self.tokens_out + other.tokens_out, self.calls + other.calls)


def _extra(alias: str, tags: Tags) -> dict:
    extra = {"metadata": {"tags": [f"{k}:{tags[k]}" for k in ("method", "stage", "case")]}}
    if alias == "gen":
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    return extra


def _usage(u, calls: int = 1) -> Usage:
    if u is None:
        return Usage(0, 0, calls)
    return Usage(getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0, calls)


def _normalise(vectors) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)


def image_data_url(path: Path, max_width: int = 1024, quality: int = 85) -> str:
    img = Image.open(path).convert("RGB")
    if img.width > max_width:
        img = img.resize((max_width, round(img.height * max_width / img.width)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class Gateway:
    def __init__(self, client: AsyncOpenAI, img_client: AsyncOpenAI | None = None, img_model: str = "img-embed"):
        self.client = client
        self.img_client = img_client or client
        self.img_model = img_model

    @classmethod
    def default(cls) -> "Gateway":
        client = AsyncOpenAI(base_url=config.GATEWAY_URL, api_key=config.GATEWAY_KEY or "none")
        if os.environ.get("IMG_EMBED_DIRECT") == "1":
            direct = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
            return cls(client, direct, model_specs()[3].display)
        return cls(client)

    async def chat_stream(self, messages: list[dict], *, alias: str, tags: Tags) -> AsyncIterator[str | Usage]:
        stream = await self.client.chat.completions.create(
            model=alias, messages=messages, temperature=0, stream=True,
            stream_options={"include_usage": True}, extra_body=_extra(alias, tags))
        usage = Usage(0, 0, 1)
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
            if chunk.usage:
                usage = _usage(chunk.usage)
        yield usage

    async def chat(self, messages: list[dict], *, alias: str, tags: Tags) -> tuple[str, Usage]:
        res = await self.client.chat.completions.create(
            model=alias, messages=messages, temperature=0, extra_body=_extra(alias, tags))
        return res.choices[0].message.content or "", _usage(res.usage)

    async def embed_text(self, texts: list[str], *, tags: Tags) -> tuple[np.ndarray, Usage]:
        res = await self.client.embeddings.create(model="text-embed", input=texts, extra_body=_extra("text-embed", tags))
        return _normalise([d.embedding for d in res.data]), _usage(res.usage)

    async def embed_multimodal(self, items: list[list[dict]], *, tags: Tags) -> tuple[np.ndarray, Usage]:
        res = await self.img_client.embeddings.create(
            model=self.img_model, input=[{"content": item} for item in items], extra_body=_extra("img-embed", tags))
        return _normalise([d.embedding for d in res.data]), _usage(res.usage)
