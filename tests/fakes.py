"""Test double for rag_api.gateway.Gateway: deterministic vectors, canned answers, recorded calls."""
import hashlib
import json

import numpy as np

from rag_api.gateway import Usage
from rag_api.rerank import RERANK_PROMPT

DIM = 64


def onehot(key: str) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[int(hashlib.md5(key.encode()).hexdigest(), 16) % DIM] = 1.0
    return v


class FakeGateway:
    def __init__(self, answer=("第2頁", "。"), fail_multimodal=False, rerank_reply='{"ranking": []}'):
        self.answer = list(answer)
        self.fail_multimodal = fail_multimodal
        self.rerank_reply = rerank_reply  # an empty ranking keeps the retrieval order
        self.calls = []  # (kind, alias_or_None, payload, tags)

    async def chat_stream(self, messages, *, alias, tags):
        self.calls.append(("chat_stream", alias, messages, tags))
        for piece in self.answer:
            yield piece
        yield Usage(100, len(self.answer), 1)

    async def chat(self, messages, *, alias, tags):
        self.calls.append(("chat", alias, messages, tags))
        if messages[0]["content"] == RERANK_PROMPT:
            return self.rerank_reply, Usage(400, 8, 1)
        return "a diagram", Usage(50, 3, 1)

    async def embed_text(self, texts, *, tags):
        self.calls.append(("embed_text", None, texts, tags))
        return np.stack([onehot(t) for t in texts]), Usage(len(texts), 0, 1)

    async def embed_multimodal(self, items, *, tags):
        self.calls.append(("embed_multimodal", None, items, tags))
        if self.fail_multimodal:
            raise RuntimeError("image embedding down")
        return np.stack([onehot(json.dumps(i, sort_keys=True)) for i in items]), Usage(len(items), 0, 1)
