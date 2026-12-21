"""The three fixed pipelines (spec §3.2). Each method streams events into the store and ends with exactly one `done`."""
import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from . import config, index
from .gateway import Usage, image_data_url
from .store import Store

METHODS = ("text", "image", "mix")
MIX_CANDIDATES = 20
MIX_PAGE_TEXT_CHARS = 3000

SYSTEM_PROMPT = (
    "Answer the user's question using only the provided document pages. Cite pages as (p.N). "
    'If the pages do not contain the answer, say "Not found in the document." Answer in the language of the question.'
)
CAPTION_PROMPT = "Describe this image in one or two sentences for search. Output only the description."
IMAGE_ONLY_QUESTION = "Find the pages that match the query image and describe what they show."


@dataclass
class Query:
    text: str | None
    image_path: Path | None


class MethodError(Exception):
    """A failure the user should read as-is (not a crash)."""


def rrf(rankings: list[list[int]], k: int = config.RRF_K) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    order = {item: i for i, item in enumerate(dict.fromkeys(x for r in rankings for x in r))}
    return sorted(scores, key=lambda item: (-scores[item], order[item]))


def fuse(text_rank: list[int], image_rank: list[int], textless: set[int], k: int = config.RRF_K) -> list[int]:
    """RRF, except that a page with no text layer is not penalised for missing from the text ranking:
    its text term is imputed from its image rank."""
    imputed = {p for p in image_rank if p in textless and p not in text_rank}
    scores: dict[int, float] = {}
    for ranking in (text_rank, image_rank):
        for rank, page in enumerate(ranking, 1):
            scores[page] = scores.get(page, 0.0) + 1.0 / (k + rank)
    for rank, page in enumerate(image_rank, 1):
        if page in imputed:
            scores[page] += 1.0 / (k + rank)
    order = {p: i for i, p in enumerate(dict.fromkeys(text_rank + image_rank))}
    return sorted(scores, key=lambda p: (-scores[p], order[p]))


def _image_part(path: Path | str) -> dict:
    return {"type": "image_url", "image_url": {"url": image_data_url(Path(path))}}


class _Run:
    """One method's run: event emission, per-step timing and token accounting."""

    def __init__(self, store: Store, gw, case_id: int, turn_id: int, method: str, query: Query):
        self.store, self.gw, self.case_id, self.turn_id = store, gw, case_id, turn_id
        self.method, self.query = method, query
        self.usage, self.current_step = Usage(), None
        self.pages = {p["id"]: p for p in store.list_pages(case_id)}
        self.chunks = store.list_chunks(case_id)
        self.retrieved: list[dict] = []
        self.answer = ""

    def emit(self, event: dict) -> None:
        self.store.append_event(self.turn_id, {**event, "method": self.method})

    def tags(self, stage: str) -> dict:
        return {"method": self.method, "stage": stage, "case": self.case_id}

    @asynccontextmanager
    async def step(self, name: str):
        self.current_step, before, t0 = name, self.usage, time.perf_counter()
        self.emit({"type": "step_start", "step": name})
        yield
        spent = Usage(self.usage.tokens_in - before.tokens_in, self.usage.tokens_out - before.tokens_out)
        self.emit({"type": "step_end", "step": name, "ms": round((time.perf_counter() - t0) * 1000),
                   "tokens": {"in": spent.tokens_in, "out": spent.tokens_out}})

    async def caption(self) -> str:
        async with self.step("caption"):
            msg = [{"role": "user", "content": [{"type": "text", "text": CAPTION_PROMPT},
                                                 _image_part(self.query.image_path)]}]
            text, u = await self.gw.chat(msg, alias="gen", tags=self.tags("caption"))
            self.usage += u
        return text.strip()

    async def text_query(self) -> str:
        caption = await self.caption() if self.query.image_path else ""
        return f"{self.query.text or ''}\n{caption}".strip()

    async def embed_text_query(self, text: str):
        vecs, u = await self.gw.embed_text([text], tags=self.tags("embed_query"))
        self.usage += u
        return vecs[0]

    async def embed_image_query(self):
        content = ([_image_part(self.query.image_path)] if self.query.image_path else []) + \
                  ([{"type": "text", "text": self.query.text}] if self.query.text else [])
        vecs, u = await self.gw.embed_multimodal([content], tags=self.tags("embed_query"))
        self.usage += u
        return vecs[0]

    def set_retrieved(self, ranked: list[tuple[int, float]]) -> None:
        # The index may be newer or older than the turn's snapshot (a file added or deleted meanwhile).
        self.pages = {p["id"]: p for p in self.store.list_pages(self.case_id)}
        ranked = [(pid, score) for pid, score in ranked if pid in self.pages]
        self.retrieved = [{"page_id": pid, "file_id": self.pages[pid]["file_id"],
                           "page_no": self.pages[pid]["page_no"], "score": round(score, 4),
                           "thumb": f"/cases/{self.case_id}/pages/{pid}.jpg"}
                          for pid, score in ranked[:config.RETRIEVE_N]]
        self.emit({"type": "retrieval", "pages": self.retrieved})

    def question_parts(self, with_query_image: bool) -> list[dict]:
        question = self.query.text or IMAGE_ONLY_QUESTION
        parts = [{"type": "text", "text": f"Question: {question}"}]
        if with_query_image and self.query.image_path:
            parts += [{"type": "text", "text": "Query image:"}, _image_part(self.query.image_path)]
        return parts

    async def generate(self, context: list[dict], with_query_image: bool) -> None:
        async with self.step("generate"):
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": context + self.question_parts(with_query_image)}]
            async for piece in self.gw.chat_stream(messages, alias="gen", tags=self.tags("generate")):
                if isinstance(piece, Usage):
                    self.usage += piece
                else:
                    self.answer += piece
                    self.emit({"type": "token", "delta": piece})

    def context_pages(self) -> list[dict]:
        return [self.pages[r["page_id"]] for r in self.retrieved[:config.CONTEXT_K]]

    # --- the three methods ---------------------------------------------------------------
    async def run_text(self) -> None:
        if not self.chunks:
            self.current_step = "retrieve"
            raise MethodError("no text found in this document")
        text = await self.text_query()
        async with self.step("embed_query"):
            qvec = await self.embed_text_query(text)
        async with self.step("retrieve"):
            self.set_retrieved(index.search_text(self.case_id, qvec, config.RETRIEVE_N))
        by_page = {}
        for c in self.chunks:
            by_page.setdefault(c["page_id"], []).append(c["text"])
        context = [{"type": "text", "text": f"[p.{p['page_no']}] " + "\n".join(by_page.get(p["id"], []))}
                   for p in self.context_pages()]
        await self.generate(context, with_query_image=False)

    async def run_image(self) -> None:
        async with self.step("embed_query"):
            qvec = await self.embed_image_query()
        async with self.step("retrieve"):
            self.set_retrieved(index.search_image(self.case_id, qvec, config.RETRIEVE_N))
        context = []
        for p in self.context_pages():
            context += [{"type": "text", "text": f"[p.{p['page_no']}]"}, _image_part(p["image_path"])]
        await self.generate(context, with_query_image=True)

    async def run_mix(self) -> None:
        text = await self.text_query()
        async with self.step("embed_query"):
            tvec = await self.embed_text_query(text) if text and self.chunks else None
            ivec = await self.embed_image_query()
        async with self.step("retrieve"):
            text_rank = index.search_text(self.case_id, tvec, MIX_CANDIDATES) if tvec is not None else []
            image_rank = index.search_image(self.case_id, ivec, MIX_CANDIDATES)
            fused = rrf([[p for p, _ in text_rank], [p for p, _ in image_rank]])
            scores = {p: 1.0 / (config.RRF_K + i) for i, p in enumerate(fused, 1)}
            self.set_retrieved([(p, scores[p]) for p in fused])
        context = []
        for p in self.context_pages():
            context += [{"type": "text", "text": f"[p.{p['page_no']}] {p['text'][:MIX_PAGE_TEXT_CHARS]}"},
                        _image_part(p["image_path"])]
        await self.generate(context, with_query_image=True)

    async def run(self) -> None:
        t0, error = time.perf_counter(), None
        try:
            await getattr(self, f"run_{self.method}")()
        except Exception as e:  # one method failing must not stop the other two (spec §3.3)
            error = str(e) if isinstance(e, MethodError) else f"{type(e).__name__}: {e}"
            self.emit({"type": "error", "step": self.current_step, "message": error})
        total_ms = round((time.perf_counter() - t0) * 1000)
        self.store.save_result(self.turn_id, self.method, self.answer, self.retrieved,
                               self.usage.tokens_in, self.usage.tokens_out, total_ms, error)
        self.emit({"type": "done", "total_ms": total_ms,
                   "tokens": {"in": self.usage.tokens_in, "out": self.usage.tokens_out},
                   "llm_calls": self.usage.calls})


async def run_turn(store: Store, gw, case_id: int, turn_id: int, query: Query) -> None:
    await asyncio.gather(*(_Run(store, gw, case_id, turn_id, m, query).run() for m in METHODS))
