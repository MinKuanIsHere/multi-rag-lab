import shutil

import pytest

from rag_api import config
from rag_api.mcp_server import make_tools
from tests.fakes import FakeGateway


@pytest.fixture
def uploads(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    path = tmp_path / "data" / "uploads"
    path.mkdir(parents=True)
    return path


async def test_mcp_ask_returns_three_methods(store, uploads, pdf_factory):
    shutil.copy(pdf_factory(["alpha", "bravo"]), uploads / "doc.pdf")
    tools = make_tools(store, FakeGateway())

    case_id = (await tools["create_case"]("mcp demo"))["case_id"]
    ingested = await tools["ingest"](case_id, "doc.pdf")
    result = await tools["ask"](case_id, "bravo?")

    assert ingested["pages"] == 2
    assert set(result["results"]) == {"text", "image", "mix"}
    assert all(r["answer"] for r in result["results"].values())
    assert (await tools["ask"](case_id, "bravo?", method="image"))["results"].keys() == {"image"}


async def test_mcp_ingest_rejects_paths_outside_uploads(store, uploads):
    tools = make_tools(store, FakeGateway())
    case_id = (await tools["create_case"]("c"))["case_id"]
    with pytest.raises(ValueError, match="must be a file in data/uploads"):
        await tools["ingest"](case_id, "../rag.db")
