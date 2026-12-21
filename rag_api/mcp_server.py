"""MCP tools over the same RAG core the HTTP API uses (spec §2.2). Run: python -m rag_api.mcp_server"""
import time
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from . import config, index
from .ingest import check_pdf, ingest_pdf, ingest_url
from .pipelines import METHODS, Query, run_turn
from .store import Store

PORT = 8001


def _upload_path(source: str) -> Path:
    uploads = (config.DATA_DIR / "uploads").resolve()
    path = (uploads / source).resolve()
    if not path.is_file() or uploads not in path.parents:
        raise ValueError(f"source must be a file in data/uploads or an http(s) URL, got {source!r}")
    return path


def make_tools(store: Store, gw) -> dict:
    async def create_case(title: str) -> dict:
        """Create an isolated case (its own files and index). Returns {case_id}."""
        return {"case_id": store.create_case(title, "mcp")}

    async def ingest(case_id: int, source: str) -> dict:
        """Add a document to a case: a file name inside data/uploads (.pdf/.html) or an http(s) URL."""
        t0 = time.perf_counter()
        if source.startswith(("http://", "https://")):
            file_id = store.add_file(case_id, source, "url", source)
            run = lambda: ingest_url(store, case_id, file_id, source)  # noqa: E731
        else:
            path = _upload_path(source)
            kind = "pdf" if path.suffix.lower() == ".pdf" else "html"
            if kind == "pdf":
                check_pdf(path)
            file_id = store.add_file(case_id, path.name, kind, "mcp", path.stat().st_size)
            run = (lambda: ingest_pdf(store, case_id, file_id, path)) if kind == "pdf" else \
                (lambda: ingest_url(store, case_id, file_id, str(path)))
        try:
            run()
            await index.build_case_index(store, gw, case_id)
        except Exception as e:
            store.delete_pages_of_file(file_id)
            store.set_file_failed(file_id, str(e) or type(e).__name__)
            raise
        pages = sum(1 for p in store.list_pages(case_id) if p["file_id"] == file_id)
        ingest_ms = round((time.perf_counter() - t0) * 1000)
        store.set_file_ready(file_id, pages, ingest_ms)
        return {"file_id": file_id, "pages": pages, "ingest_ms": ingest_ms}

    async def ask(case_id: int, question: str, image_path: str | None = None, method: str = "all") -> dict:
        """Ask a case with text RAG, image RAG and mixed RAG; method is text|image|mix|all.
        image_path, if given, is a file name inside data/uploads used as the query image."""
        if method not in (*METHODS, "all"):
            raise ValueError("method must be text, image, mix or all")
        image = _upload_path(image_path) if image_path else None
        turn_id = store.add_turn(case_id, question, str(image) if image else None)
        await run_turn(store, gw, case_id, turn_id, Query(question or None, image))
        results = {r["method"]: {"answer": r["answer"], "pages": [p["page_no"] for p in r["retrieved_pages"]],
                                 "total_ms": r["total_ms"], "tokens": {"in": r["tokens_in"], "out": r["tokens_out"]},
                                 "error": r["error"]}
                   for r in store.list_results(case_id) if r["turn_id"] == turn_id}
        return {"turn_id": turn_id, "results": {m: v for m, v in results.items() if method in ("all", m)}}

    return {"create_case": create_case, "ingest": ingest, "ask": ask}


def build_server(store: Store, gw) -> MCPServer:
    server = MCPServer("multi-rag-lab", instructions="Compare text, image and mixed RAG over uploaded documents. "
                                                      "Create a case, ingest documents into it, then ask.")
    for fn in make_tools(store, gw).values():
        server.tool()(fn)
    return server


if __name__ == "__main__":
    from .gateway import Gateway

    build_server(Store(config.DB_PATH), Gateway.default()).run("streamable-http", host="0.0.0.0", port=PORT)
