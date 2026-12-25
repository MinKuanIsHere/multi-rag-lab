import base64
import io
import json
import re

from PIL import Image

from eval.showcase import build_showcase


def _fixture(store, tmp_path):
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    case = store.create_case("eval-doc", "eval")
    live = store.create_case("my private chat", "ui")
    file_id = store.add_file(case, "doc.pdf", "pdf", "/app/data/cases/1/uploads/doc.pdf", 1234)
    store.set_file_ready(file_id, 2, 500)
    pages = []
    for no in (1, 2):
        img = tmp_path / f"p{no}.jpg"
        Image.new("RGB", (800, 1000), "white").save(img)
        pages.append(store.add_page(case, file_id, no, str(img), f"text {no}"))
    query = tmp_path / "q.png"
    Image.new("RGB", (50, 50), "red").save(query)
    turn = store.add_turn(case, "q?", str(query))
    for m in ("text", "image", "mix"):
        store.append_event(turn, {"type": "retrieval", "method": m,
                                  "pages": [{"page_id": pages[1], "page_no": 2, "score": 0.9,
                                             "thumb": f"/cases/{case}/pages/{pages[1]}.jpg"}]})
        store.append_event(turn, {"type": "done", "method": m, "total_ms": 1, "tokens": {"in": 1, "out": 1},
                                  "llm_calls": 1})
    store.add_turn(live, "secret question", None)
    (eval_dir / "goldset.jsonl").write_text(json.dumps(
        {"id": "g01", "input_type": "text", "doc_id": "doc.pdf", "question": "q?", "gold_pages": [2], "answer": "42"}) + "\n")
    (eval_dir / "results.jsonl").write_text("".join(json.dumps(
        {"round": 1, "id": "g01", "method": m, "turn_id": turn, "case_id": case, "ranked_page_nos": [2],
         "stage_rankings": {"retrieve": [1, 2], "rerank": [2]},
         "score": 1.0, "pred": "42"}) + "\n" for m in ("text", "image", "mix")))
    (eval_dir / "report.html").write_text("<html><body>English report</body></html>")
    (eval_dir / "report.zh-TW.html").write_text("<html><body>zh report</body></html>")
    return build_showcase(store, eval_dir, "<h1>multi-rag-lab</h1><p>overview text</p>")


def _data(html):
    raw = re.search(r'<script id="showcase-data" type="application/json">(.*?)</script>', html, re.S).group(1)
    return json.loads(raw)


def test_single_file_no_server_paths(store, tmp_path):
    html = _fixture(store, tmp_path)
    for bad in ('src="/', 'href="/', 'src="http', '<link rel="stylesheet" href='):
        assert bad not in html, bad
    raw = re.search(r'<script id="showcase-data" type="application/json">(.*?)</script>', html, re.S).group(1)
    for path in ("/cases/", "/turns/", "/readme", "/report", "/app/data"):
        assert path not in raw, path


def test_only_eval_cases_included(store, tmp_path):
    html = _fixture(store, tmp_path)
    data = _data(html)
    assert [c["case"]["title"] for c in data["cases"]] == ["eval-doc"]
    assert "my private chat" not in html and "secret question" not in html


def test_ground_truth_embedded(store, tmp_path):
    turn = _data(_fixture(store, tmp_path))["cases"][0]["turns"][0]["turn"]
    assert turn["eval"]["gold_pages"] == [2]
    assert turn["eval"]["methods"]["image"]["rank"] == 1
    assert turn["eval"]["methods"]["image"]["retrieval_rank"] == 2 and turn["eval"]["input_type"] == "text"
    assert turn["query_image_url"].startswith("data:image/jpeg;base64,")


def test_thumbnails_and_files_embedded(store, tmp_path):
    data = _data(_fixture(store, tmp_path))
    case_id = str(data["cases"][0]["case"]["id"])
    thumbs = [p["thumb"] for e in data["cases"][0]["turns"][0]["events"] for p in e.get("pages", [])]
    assert thumbs and all(t in data["thumbs"] for t in thumbs)  # a key: every page image is stored once
    assert len(data["thumbs"]) == len(set(thumbs))
    assert all(v.startswith("data:image/jpeg;base64,") for v in data["thumbs"].values())
    assert data["files"][case_id][0]["size_bytes"] == 1234 and "origin" not in data["files"][case_id][0]
    assert data["overview"].startswith("<h1>multi-rag-lab") and "readme" not in data
    assert "English report" in data["report"]["en"] and "zh report" in data["report"]["zh-TW"]


def test_no_map_without_its_data(store, tmp_path):
    assert "maps" not in _data(_fixture(store, tmp_path))


def test_map_embedded_with_smaller_thumbnails_for_the_other_pages(store, tmp_path):
    before = _data(_fixture(store, tmp_path))
    embedding_map = {"models": {}, "accuracy": {}, "cases": {"1": {"text": None, "image": {"dots": [], "questions": {}}}}}
    (tmp_path / "eval" / "embedding_map.json").write_text(json.dumps(embedding_map))
    data = _data(build_showcase(store, tmp_path / "eval", "<h1>multi-rag-lab</h1><p>overview text</p>"))
    maps = data.pop("maps")
    assert data == before  # the replay data does not change
    thumbs = maps.pop("thumbs")
    assert maps == embedding_map
    assert list(thumbs) == ["p1"] and list(data["thumbs"]) == ["p2"]  # page 1 is in no ranking; no page is stored twice
    width = lambda url: Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).width  # noqa: E731
    assert width(thumbs["p1"]) < width(data["thumbs"]["p2"])


def test_attribution_and_banner(store, tmp_path):
    html = _fixture(store, tmp_path)
    assert "CC BY-NC 4.0" in html and "Demo: replays recorded runs" in html and '<dialog id="demo-only">' in html


def test_size_reasonable(store, tmp_path):
    assert len(_fixture(store, tmp_path).encode()) < 15 * 1024 * 1024
