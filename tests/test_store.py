import sqlite3

from rag_api.store import Store


def test_cases_listed_newest_first(store):
    store.create_case("a")
    store.create_case("b")
    assert [c["title"] for c in store.list_cases()] == ["b", "a"]


def test_delete_case_cascades(store):
    case = store.create_case("a")
    file_id = store.add_file(case, "x.pdf", "pdf", "upload")
    page = store.add_page(case, file_id, 1, "p1.jpg", "hello")
    store.add_chunks(case, page, ["hello"])
    turn = store.add_turn(case, "q", None)
    store.append_event(turn, {"type": "done", "method": "text"})

    store.delete_case(case)

    assert store.list_pages(case) == []
    assert store.list_chunks(case) == []
    assert store.list_turns(case) == []
    assert store.events_after(turn, 0) == []


def test_events_after_returns_in_order(store):
    turn = store.add_turn(store.create_case("a"), "q", None)
    for i in range(3):
        store.append_event(turn, {"type": "token", "delta": str(i)})

    events = store.events_after(turn, 1)

    assert [e["seq"] for e in events] == [2, 3]
    assert [e["delta"] for e in events] == ["1", "2"]


def test_survives_reopen(tmp_path):
    Store(tmp_path / "rag.db").create_case("kept")
    assert [c["title"] for c in Store(tmp_path / "rag.db").list_cases()] == ["kept"]


def test_store_migrates_old_files_table(tmp_path):
    db = sqlite3.connect(tmp_path / "old.db")
    db.executescript("""
      CREATE TABLE cases (id INTEGER PRIMARY KEY, title TEXT NOT NULL, source TEXT NOT NULL, created_at REAL NOT NULL);
      CREATE TABLE files (id INTEGER PRIMARY KEY, case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
        name TEXT NOT NULL, kind TEXT NOT NULL, origin TEXT NOT NULL, pages INTEGER, ingest_ms INTEGER,
        created_at REAL NOT NULL);
      INSERT INTO cases VALUES (1, 'old', 'eval', 0);
      INSERT INTO files VALUES (1, 1, 'a.pdf', 'pdf', 'upload', 15, 1000, 0);
    """)
    saved = tmp_path / "b.pdf"
    saved.write_bytes(b"x" * 1234)
    db.execute("INSERT INTO files VALUES (2, 1, 'b.pdf', 'pdf', ?, 3, 500, 0)", (str(saved),))
    db.commit()
    db.close()
    rows = Store(tmp_path / "old.db").list_files(1)
    assert [(r["name"], r["status"], r["pages"], r["size_bytes"]) for r in rows] == [
        ("a.pdf", "ready", 15, None), ("b.pdf", "ready", 3, 1234)]
