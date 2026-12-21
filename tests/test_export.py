import json
import re
from pathlib import Path

import httpx
from PIL import Image

from rag_api import index, pipelines
from rag_api.app import create_app
from rag_api.export import export_case
from rag_api.pipelines import Query, run_turn
from tests.fakes import FakeGateway


async def _finished_case(store, tmp_path, monkeypatch):
    monkeypatch.setattr(index, "image_data_url", lambda path, max_width=1024: f"data:{path}")
    monkeypatch.setattr(pipelines, "image_data_url", lambda path, max_width=1024: f"data:{path}")
    gw = FakeGateway()
    case = store.create_case("demo")
    file_id = store.add_file(case, "doc.pdf", "pdf", "upload")
    for no in (1, 2, 3):
        img = tmp_path / f"p{no}.jpg"
        Image.new("RGB", (800, 1000), "white").save(img)
        page = store.add_page(case, file_id, no, str(img), f"text {no}")
        store.add_chunks(case, page, [f"text {no}"])
    await index.build_case_index(store, gw, case)
    query_img = tmp_path / "q.png"
    Image.new("RGB", (50, 50), "red").save(query_img)
    turn = store.add_turn(case, "where?", str(query_img))
    await run_turn(store, gw, case, turn, Query("where?", query_img))
    return case, turn


def _case_data(html: str) -> dict:
    raw = re.search(r'<script id="case-data" type="application/json">(.*?)</script>', html, re.S).group(1)
    return json.loads(raw)


async def test_export_is_self_contained(store, tmp_path, monkeypatch):
    case, _ = await _finished_case(store, tmp_path, monkeypatch)
    html = export_case(store, case)
    assert 'id="case-data"' in html
    assert "data:image/jpeg;base64," in html
    assert 'src="/' not in html and 'href="/' not in html
    data = json.dumps(_case_data(html))
    assert "/cases/" not in data and "/turns/" not in data


def test_ui_copy_is_english():
    web = Path(__file__).resolve().parent.parent / "web"
    for name in ("index.html", "app.js"):
        cjk = re.findall(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]+", (web / name).read_text())
        assert not cjk, f"{name}: {cjk}"


async def test_export_escapes_markup_in_case_data(store, tmp_path, monkeypatch):
    case, turn = await _finished_case(store, tmp_path, monkeypatch)
    store.append_event(turn, {"type": "token", "method": "text", "delta": "<!--<script>x</script>"})
    raw = re.search(r'<script id="case-data" type="application/json">(.*?)</script>',
                    export_case(store, case), re.S).group(1)
    assert "<" not in raw


async def test_export_embeds_all_events(store, tmp_path, monkeypatch):
    case, turn = await _finished_case(store, tmp_path, monkeypatch)
    data = _case_data(export_case(store, case))
    assert len(data["turns"][0]["events"]) == len(store.events_after(turn, 0))
    assert data["turns"][0]["turn"]["query_image_url"].startswith("data:image/jpeg;base64,")


async def test_export_endpoint_and_query_image_route(store, tmp_path, monkeypatch):
    case, turn = await _finished_case(store, tmp_path, monkeypatch)
    app = create_app(store=store, gateway=FakeGateway())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        resp = await c.get(f"/cases/{case}/export")
        assert resp.status_code == 200
        assert f'case-{case}.html' in resp.headers["content-disposition"]
        detail = (await c.get(f"/cases/{case}")).json()
        url = detail["turns"][0]["turn"]["query_image_url"]
        assert url == f"/turns/{turn}/query.jpg"
        assert (await c.get(url)).status_code == 200
