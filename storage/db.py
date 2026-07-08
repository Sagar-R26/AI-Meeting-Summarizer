import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from core.config import settings
from core.exceptions import StorageError
from core.logger import get_logger

logger = get_logger(__name__)

_CREATE_SESSIONS = """
CREATE TABLE IF NOT EXISTS sessions (
    id              TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    audio_filename  TEXT NOT NULL,
    language        TEXT NOT NULL DEFAULT 'en',
    speaker_count   INTEGER NOT NULL DEFAULT 0,
    transcript      TEXT NOT NULL,
    summary         TEXT NOT NULL,
    key_topics      TEXT NOT NULL DEFAULT '[]',
    decisions       TEXT NOT NULL DEFAULT '[]',
    open_questions  TEXT NOT NULL DEFAULT '[]',
    context         TEXT
);
"""

_CREATE_ACTION_ITEMS = """
CREATE TABLE IF NOT EXISTS action_items (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    task        TEXT NOT NULL,
    owner       TEXT NOT NULL DEFAULT 'Unassigned',
    due_date    TEXT
);
"""

_CREATE_CHROMA_REFS = """
CREATE TABLE IF NOT EXISTS chroma_refs (
    session_id       TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    collection_name  TEXT NOT NULL
);
"""


def init_db(db_path: Path | None = None) -> None:
    path = db_path or settings.db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Initialising database at: %s", path)

    con = sqlite3.connect(str(path))
    try:
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA foreign_keys=ON;")
        con.execute(_CREATE_SESSIONS)
        con.execute(_CREATE_ACTION_ITEMS)
        con.execute(_CREATE_CHROMA_REFS)
        con.commit()
    except sqlite3.Error as exc:
        raise StorageError(f"Database init error: {exc}") from exc
    finally:
        con.close()

    logger.info("Database ready.")


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or settings.db_path
    try:
        con = sqlite3.connect(str(path))
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON;")
        con.execute("PRAGMA journal_mode=WAL;")
        return con
    except sqlite3.Error as exc:
        raise StorageError(f"Database connection error: {exc}") from exc


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
