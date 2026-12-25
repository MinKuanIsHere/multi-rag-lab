"""The three fixed pipelines (spec §3.2). Each method streams events into the store and ends with exactly one `done`."""
import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from . import config, index
from .gateway import Usage, image_data_url
from .pagerefs import page_refs, referenced_pages
from .rerank import build_messages, parse_ranking
from .store import Store

METHODS = ("text", "image", "mix")
MIX_CANDIDATES = 20
MIX_PAGE_TEXT_CHARS = 3000

SYSTEM_PROMPT = (
    "Answer the user's question using only the provided document pages. Cite pages as (p.N). "
    'If the pages do not contain the answer, say "Not found in the document." Answer in the language of the question.'
)
CAPTION_PROMPT = "Describe this image in one or two sentences for search. Output only the description."
IMAGE_ONLY_QUESTION = ("Which page of the document shows this image? Give the page number first, then describe "
                       "briefly what the page shows.")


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


def _image_part(path: Path | str, max_width: int = 1024) -> dict:
    return {"type": "image_url", "image_url": {"url": image_data_url(Path(path), max_width=max_width)}}


# What a question sends to the caption and embedding models; eval.question_vectors reuses these to embed it again.
def caption_messages(image_path: Path) -> list[dict]:
    return [{"role": "user", "content": [{"type": "text", "text": CAPTION_PROMPT}, _image_part(image_path)]}]


def text_query(query: Query, caption: str) -> str:
    return f"{query.text or ''}\n{caption}".strip()


def image_query_content(query: Query) -> list[dict]:
    return ([_image_part(query.image_path)] if query.image_path else []) + \
           ([{"type": "text", "text": query.text}] if query.text else [])


def page_text(page: dict, chunks: list[dict]) -> str:
    """All chunks of one page (text RAG reads chunks, not the page), or its page text when it has none."""
    own = [c["text"] for c in chunks if c["page_id"] == page["id"]]
    return "\n".join(own) if own else (page["text"] or "")


def answer_text(method: str, page: dict, chunks: list[dict]) -> str:
    """The text of one page that text or mixed RAG gives the model when it answers; eval.showcase shows the same text."""
    text = page_text(page, chunks) if method == "text" else (page["text"] or "")[:MIX_PAGE_TEXT_CHARS]
    return f"[p.{page['page_no']}] {text}"


class _Run:
    """One method's run: event emission, per-step timing and token accounting."""

    def __init__(self, store: Store, gw, case_id: int, turn_id: int, method: str, query: Query):
        self.store, self.gw, self.case_id, self.turn_id = store, gw, case_id, turn_id
        self.method, self.query = method, query
        self.usage, self.current_step = Usage(), None
        self.pages = {p["id"]: p for p in store.list_pages(case_id)}
        self.chunks = store.list_chunks(case_id)
        self.ranking: list[int] = []  # page ids, current stage
        self.scores: dict[int, float] = {}
        self.retrieved: list[dict] = []  # top RETRIEVE_N of the final stage
        self.caption_text = ""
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
            text, u = await self.gw.chat(caption_messages(self.query.image_path), alias="gen", tags=self.tags("caption"))
            self.usage += u
        return text.strip()

    async def text_query(self) -> str:
        self.caption_text = await self.caption() if self.query.image_path else ""
        return text_query(self.query, self.caption_text)

    async def embed_text_query(self, text: str):
        vecs, u = await self.gw.embed_text([text], tags=self.tags("embed_query"))
        self.usage += u
        return vecs[0]

    async def embed_image_query(self):
        vecs, u = await self.gw.embed_multimodal([image_query_content(self.query)], tags=self.tags("embed_query"))
        self.usage += u
        return vecs[0]

    def set_stage(self, stage: str, page_ids: list[int], extra: dict | None = None) -> None:
        """Make `page_ids` the current ranking and emit it as one retrieval stage (top RETRIEVE_N)."""
        self.ranking = [pid for pid in dict.fromkeys(page_ids) if pid in self.pages]
        score = lambda pid: round(self.scores[pid], 4) if pid in self.scores else None  # noqa: E731
        self.retrieved = [{"page_id": pid, "file_id": self.pages[pid]["file_id"], "page_no": self.pages[pid]["page_no"],
                           "score": score(pid), "thumb": f"/cases/{self.case_id}/pages/{pid}.jpg"}
                          for pid in self.ranking[:config.RETRIEVE_N]]
        self.emit({"type": "retrieval", "stage": stage, "pages": self.retrieved, **(extra or {})})

    def retrieved_from_index(self, ranked: list[tuple[int, float]]) -> list[int]:
        # The index may be newer or older than the turn's snapshot (a file added or deleted meanwhile).
        self.pages = {p["id"]: p for p in self.store.list_pages(self.case_id)}
        self.scores.update(ranked)
        return [pid for pid, _ in ranked if pid in self.pages]

    def question_parts(self, with_query_image: bool) -> list[dict]:
        question = self.query.text or IMAGE_ONLY_QUESTION
        parts = [{"type": "text", "text": f"Question: {question}"}]
        if with_query_image and self.query.image_path:
            parts += [{"type": "text", "text": "Query image:"}, _image_part(self.query.image_path)]
        elif self.caption_text:  # text RAG never sees the image itself, only its caption
            parts.append({"type": "text", "text": f"Query image (described): {self.caption_text}"})
        return parts

    def evidence(self, pid: int, for_rerank: bool) -> list[dict]:
        """What this method shows of one page: text RAG text, image RAG the image, mixed RAG both."""
        page = self.pages[pid]
        width = config.RERANK_IMAGE_WIDTH if for_rerank else 1024
        if self.method == "image":  # candidates are never labelled by page number
            label = [] if for_rerank else [{"type": "text", "text": f"[p.{page['page_no']}]"}]
            return label + [_image_part(page["image_path"], width)]
        if not for_rerank:
            text = answer_text(self.method, page, self.chunks)
        else:
            text = page_text(page, self.chunks)[:1500] if self.method == "text" else (page["text"] or "")[:1000]
        return [{"type": "text", "text": text}] + ([_image_part(page["image_path"], width)] if self.method == "mix" else [])

    async def page_refs_and_rerank(self) -> None:
        """Stages after retrieval: pages named in the question join the candidates, then the generator reranks."""
        files = {f["id"]: f["kind"] for f in self.store.list_files(self.case_id)}
        refs = [pid for pid in referenced_pages(list(self.pages.values()), files, page_refs(self.query.text))
                if pid in self.pages]
        self.set_stage("page_ref", (refs + [p for p in self.ranking if p not in refs])[:config.RERANK_N], {"refs": refs})
        async with self.step("rerank"):
            candidates = [self.evidence(pid, for_rerank=True) for pid in self.ranking]
            messages = build_messages(self.question_parts(with_query_image=self.method != "text"), candidates)
            reply, u = await self.gw.chat(messages, alias="gen", tags=self.tags("rerank"))
            self.usage += u
        order = parse_ranking(reply, len(self.ranking))
        if order is None:
            self.emit({"type": "rerank_fallback"})
            order = list(range(len(self.ranking)))
        self.set_stage("rerank", [self.ranking[i] for i in order])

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

    async def finish(self) -> None:
        await self.page_refs_and_rerank()
        context = [part for pid in self.ranking[:config.CONTEXT_K] for part in self.evidence(pid, for_rerank=False)]
        await self.generate(context, with_query_image=self.method != "text")

    # --- the three methods ---------------------------------------------------------------
    async def run_text(self) -> None:
        if not self.chunks:
            self.current_step = "retrieve"
            raise MethodError("no text found in this document")
        text = await self.text_query()
        async with self.step("embed_query"):
            qvec = await self.embed_text_query(text)
        async with self.step("retrieve"):
            self.set_stage("retrieve", self.retrieved_from_index(index.search_text(self.case_id, qvec, config.RERANK_N)))
        await self.finish()

    async def run_image(self) -> None:
        async with self.step("embed_query"):
            qvec = await self.embed_image_query()
        async with self.step("retrieve"):
            self.set_stage("retrieve", self.retrieved_from_index(index.search_image(self.case_id, qvec, config.RERANK_N)))
        await self.finish()

    async def run_mix(self) -> None:
        text = await self.text_query()
        async with self.step("embed_query"):
            tvec = await self.embed_text_query(text) if text and self.chunks else None
            ivec = await self.embed_image_query()
        async with self.step("retrieve"):
            text_rank = self.retrieved_from_index(
                index.search_text(self.case_id, tvec, MIX_CANDIDATES) if tvec is not None else [])
            image_rank = self.retrieved_from_index(index.search_image(self.case_id, ivec, MIX_CANDIDATES))
            self.scores = {}  # text and image scores are not comparable; mixed RAG ranks by fusion only
            textless = {pid for pid, p in self.pages.items() if len((p["text"] or "").strip()) < config.TEXTLESS_CHARS}
            self.set_stage("retrieve_plain", rrf([text_rank, image_rank])[:config.RERANK_N])
            self.set_stage("retrieve", fuse(text_rank, image_rank, textless)[:config.RERANK_N])
        await self.finish()

    async def run(self) -> None:
        t0, error = time.perf_counter(), None
        try:
            await asyncio.wait_for(getattr(self, f"run_{self.method}")(), config.METHOD_TIMEOUT_S)
        except Exception as e:  # one method failing must not stop the other two (spec §3.3)
            error = (f"timed out after {config.METHOD_TIMEOUT_S} s (a model call did not finish)"
                     if isinstance(e, TimeoutError) else str(e) if isinstance(e, MethodError)
                     else f"{type(e).__name__}: {e}")
        if error:
            self.emit({"type": "error", "step": self.current_step, "message": error})
        total_ms = round((time.perf_counter() - t0) * 1000)
        self.store.save_result(self.turn_id, self.method, self.answer, self.retrieved,
                               self.usage.tokens_in, self.usage.tokens_out, total_ms, error)
        self.emit({"type": "done", "total_ms": total_ms,
                   "tokens": {"in": self.usage.tokens_in, "out": self.usage.tokens_out},
                   "llm_calls": self.usage.calls})


async def run_turn(store: Store, gw, case_id: int, turn_id: int, query: Query) -> None:
    await asyncio.gather(*(_Run(store, gw, case_id, turn_id, m, query).run() for m in METHODS))
