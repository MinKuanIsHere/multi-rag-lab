import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
  id INTEGER PRIMARY KEY, title TEXT NOT NULL, source TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS files (
  id INTEGER PRIMARY KEY, case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  name TEXT NOT NULL, kind TEXT NOT NULL, origin TEXT NOT NULL,
  pages INTEGER, ingest_ms INTEGER, created_at REAL NOT NULL,
  size_bytes INTEGER, status TEXT NOT NULL DEFAULT 'ingesting', progress TEXT, error TEXT, ingest_steps TEXT);
CREATE TABLE IF NOT EXISTS pages (
  id INTEGER PRIMARY KEY, case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
  page_no INTEGER NOT NULL, image_path TEXT NOT NULL, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY, case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  page_id INTEGER NOT NULL REFERENCES pages(id) ON DELETE CASCADE, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS turns (
  id INTEGER PRIMARY KEY, case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL, query_text TEXT, query_image_path TEXT, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS events (
  turn_id INTEGER NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
  seq INTEGER NOT NULL, t_ms INTEGER NOT NULL, json TEXT NOT NULL, PRIMARY KEY (turn_id, seq));
CREATE TABLE IF NOT EXISTS results (
  turn_id INTEGER NOT NULL REFERENCES turns(id) ON DELETE CASCADE, method TEXT NOT NULL,
  answer TEXT, retrieved_pages_json TEXT, tokens_in INTEGER, tokens_out INTEGER,
  total_ms INTEGER, error TEXT, PRIMARY KEY (turn_id, method));
"""


class Store:
    """SQLite access. One connection shared across threads, serialised by a lock."""

    def __init__(self, db_path: Path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript(SCHEMA)
            self._migrate()
            self._backfill_sizes()

    def _backfill_sizes(self) -> None:
        """Files recorded before sizes were stored get theirs from the saved upload, when it still exists."""
        rows = self._db.execute("SELECT id, origin FROM files WHERE size_bytes IS NULL AND kind != 'url'").fetchall()
        with self._db:
            for r in rows:
                path = Path(r["origin"])
                if path.is_file():
                    self._db.execute("UPDATE files SET size_bytes=? WHERE id=?", (path.stat().st_size, r["id"]))

    def _migrate(self) -> None:
        """Bring a v0.1 database up to date without losing its cases."""
        cols = {r["name"] for r in self._db.execute("PRAGMA table_info(files)")}
        if "ingest_steps" not in cols:  # v0.4: offline time, tokens and calls per ingest step (JSON)
            with self._db:
                self._db.execute("ALTER TABLE files ADD COLUMN ingest_steps TEXT")
        if "status" in cols:
            return
        with self._db:
            for ddl in ("size_bytes INTEGER", "status TEXT NOT NULL DEFAULT 'ingesting'", "progress TEXT", "error TEXT"):
                self._db.execute(f"ALTER TABLE files ADD COLUMN {ddl}")
            self._db.execute("UPDATE files SET status = CASE WHEN pages IS NULL THEN 'failed' ELSE 'ready' END")

    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock, self._db:
            return self._db.execute(sql, args)

    def _rows(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args).fetchall()]

    # cases
    def create_case(self, title: str, source: str = "ui") -> int:
        return self._exec("INSERT INTO cases(title, source, created_at) VALUES (?,?,?)",
                          (title, source, time.time())).lastrowid

    def list_cases(self) -> list[dict]:
        return self._rows("SELECT * FROM cases ORDER BY id DESC")

    def get_case(self, case_id: int) -> dict | None:
        rows = self._rows("SELECT * FROM cases WHERE id=?", (case_id,))
        return rows[0] if rows else None

    def delete_case(self, case_id: int) -> None:
        self._exec("DELETE FROM cases WHERE id=?", (case_id,))

    def set_case_title(self, case_id: int, title: str) -> None:
        self._exec("UPDATE cases SET title=? WHERE id=?", (title, case_id))

    # files
    def add_file(self, case_id: int, name: str, kind: str, origin: str, size_bytes: int | None = None) -> int:
        return self._exec("INSERT INTO files(case_id, name, kind, origin, created_at, size_bytes) VALUES (?,?,?,?,?,?)",
                          (case_id, name, kind, origin, time.time(), size_bytes)).lastrowid

    def set_file_progress(self, file_id: int, progress: str) -> None:
        self._exec("UPDATE files SET progress=? WHERE id=?", (progress, file_id))

    def set_file_ready(self, file_id: int, pages: int, ingest_ms: int, steps: dict | None = None) -> None:
        self._exec("UPDATE files SET pages=?, ingest_ms=?, status='ready', progress=NULL, ingest_steps=? WHERE id=?",
                   (pages, ingest_ms, json.dumps(steps) if steps is not None else None, file_id))

    def set_file_failed(self, file_id: int, error: str) -> None:
        self._exec("UPDATE files SET status='failed', progress=NULL, error=? WHERE id=?", (error, file_id))

    def mark_interrupted_ingests(self) -> list[dict]:
        """Files left 'ingesting' by a restart become failed, and their partial pages are dropped."""
        rows = self._rows("SELECT id, case_id FROM files WHERE status='ingesting'")
        for r in rows:
            self.delete_pages_of_file(r["id"])
            self.set_file_failed(r["id"], "interrupted")
        return rows

    def list_files(self, case_id: int) -> list[dict]:
        return self._rows("SELECT * FROM files WHERE case_id=? ORDER BY id", (case_id,))

    def delete_file(self, file_id: int) -> None:
        self._exec("DELETE FROM files WHERE id=?", (file_id,))

    # pages and chunks
    def add_page(self, case_id: int, file_id: int, page_no: int, image_path: str, text: str) -> int:
        return self._exec("INSERT INTO pages(case_id, file_id, page_no, image_path, text) VALUES (?,?,?,?,?)",
                          (case_id, file_id, page_no, image_path, text)).lastrowid

    def delete_pages_of_file(self, file_id: int) -> None:
        self._exec("DELETE FROM pages WHERE file_id=?", (file_id,))

    def list_pages(self, case_id: int) -> list[dict]:
        return self._rows("SELECT id, file_id, page_no, image_path, text FROM pages WHERE case_id=? ORDER BY id",
                          (case_id,))

    def add_chunks(self, case_id: int, page_id: int, texts: list[str]) -> list[int]:
        return [self._exec("INSERT INTO chunks(case_id, page_id, text) VALUES (?,?,?)",
                           (case_id, page_id, t)).lastrowid for t in texts]

    def list_chunks(self, case_id: int) -> list[dict]:
        return self._rows("SELECT id, page_id, text FROM chunks WHERE case_id=? ORDER BY id", (case_id,))

    # turns, events, results
    def add_turn(self, case_id: int, query_text: str | None, query_image_path: str | None) -> int:
        idx = len(self.list_turns(case_id)) + 1
        return self._exec("INSERT INTO turns(case_id, idx, query_text, query_image_path, created_at) "
                          "VALUES (?,?,?,?,?)", (case_id, idx, query_text, query_image_path, time.time())).lastrowid

    def get_turn(self, turn_id: int) -> dict | None:
        rows = self._rows("SELECT * FROM turns WHERE id=?", (turn_id,))
        return rows[0] if rows else None

    def list_turns(self, case_id: int) -> list[dict]:
        return self._rows("SELECT * FROM turns WHERE case_id=? ORDER BY idx", (case_id,))

    def append_event(self, turn_id: int, event: dict) -> int:
        with self._lock, self._db:
            seq, started = self._db.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1, (SELECT created_at FROM turns WHERE id=?) FROM events "
                "WHERE turn_id=?", (turn_id, turn_id)).fetchone()
            t_ms = int((time.time() - (started or time.time())) * 1000)
            self._db.execute("INSERT INTO events(turn_id, seq, t_ms, json) VALUES (?,?,?,?)",
                             (turn_id, seq, t_ms, json.dumps(event, ensure_ascii=False)))
        return seq

    def events_after(self, turn_id: int, seq: int) -> list[dict]:
        rows = self._rows("SELECT seq, t_ms, json FROM events WHERE turn_id=? AND seq>? ORDER BY seq", (turn_id, seq))
        return [{**json.loads(r["json"]), "seq": r["seq"], "t_ms": r["t_ms"]} for r in rows]

    def save_result(self, turn_id: int, method: str, answer: str, retrieved_pages: list[dict],
                    tokens_in: int, tokens_out: int, total_ms: int, error: str | None) -> None:
        self._exec("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?)",
                   (turn_id, method, answer, json.dumps(retrieved_pages, ensure_ascii=False),
                    tokens_in, tokens_out, total_ms, error))

    def list_results(self, case_id: int) -> list[dict]:
        rows = self._rows("SELECT r.* FROM results r JOIN turns t ON t.id = r.turn_id WHERE t.case_id=? "
                          "ORDER BY t.idx, r.method", (case_id,))
        for r in rows:
            r["retrieved_pages"] = json.loads(r.pop("retrieved_pages_json") or "[]")
        return rows
