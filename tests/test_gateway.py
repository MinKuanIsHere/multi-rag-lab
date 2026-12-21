from types import SimpleNamespace as NS

import numpy as np

from rag_api.gateway import Gateway, Usage

TAGS = {"method": "image", "stage": "generate", "case": 7}


class FakeStream:
    def __init__(self, chunks):
        self._chunks = iter(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration


class FakeClient:
    """Records every request; returns canned chat / stream / embedding responses."""

    def __init__(self, stream_chunks=(), vectors=((3.0, 4.0),)):
        self.calls = []
        self._stream_chunks = list(stream_chunks)
        self._vectors = vectors
        self.chat = NS(completions=NS(create=self._chat))
        self.embeddings = NS(create=self._embed)

    async def _chat(self, **kw):
        self.calls.append(kw)
        if kw.get("stream"):
            return FakeStream(self._stream_chunks)
        return NS(choices=[NS(message=NS(content="ok"))], usage=NS(prompt_tokens=5, completion_tokens=1))

    async def _embed(self, **kw):
        self.calls.append(kw)
        return NS(data=[NS(embedding=list(v)) for v in self._vectors], usage=NS(prompt_tokens=4))


def delta(text):
    return NS(choices=[NS(delta=NS(content=text))], usage=None)


async def test_gen_call_sends_tags_temperature_and_thinking_off():
    client = FakeClient()
    await Gateway(client).chat([{"role": "user", "content": "hi"}], alias="gen", tags=TAGS)
    kw = client.calls[0]
    assert kw["model"] == "gen"
    assert kw["temperature"] == 0
    assert kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert kw["extra_body"]["metadata"]["tags"] == ["method:image", "stage:generate", "case:7"]


async def test_chat_stream_yields_deltas_then_usage():
    final = NS(choices=[], usage=NS(prompt_tokens=10, completion_tokens=2))
    client = FakeClient(stream_chunks=[delta("第2"), delta("頁"), final])
    got = [x async for x in Gateway(client).chat_stream([], alias="gen", tags=TAGS)]
    assert got == ["第2", "頁", Usage(10, 2, 1)]


async def test_embed_multimodal_wraps_items_in_content():
    client = FakeClient()
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    vecs, usage = await Gateway(client).embed_multimodal([[part]], tags=TAGS)
    assert client.calls[0]["input"] == [{"content": [part]}]
    assert client.calls[0]["model"] == "img-embed"
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)
    assert usage == Usage(4, 0, 1)
