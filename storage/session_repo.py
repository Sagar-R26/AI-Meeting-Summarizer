import json
import uuid
from dataclasses import dataclass
from pathlib import Path

from core.exceptions import StorageError
from core.logger import get_logger
from core.config import settings
from pipeline.output_parser import ActionItem, MeetingOutput
from storage.db import get_connection, utc_now

logger = get_logger(__name__)


@dataclass
class SessionSummary:
    id: str
    created_at: str
    audio_filename: str
    language: str
    speaker_count: int
    summary: str


@dataclass
class SessionDetail:
    id: str
    created_at: str
    audio_filename: str
    language: str
    speaker_count: int
    transcript: str
    summary: str
    key_topics: list[str]
    decisions: list[str]
    action_items: list[ActionItem]
    open_questions: list[str]
    context: str | None
    chroma_collection: str | None


def save_session(
    audio_filename: str,
    transcript: str,
    output: MeetingOutput,
    speaker_count: int,
    context: str | None = None,
) -> str:
    session_id = str(uuid.uuid4())
    now = utc_now()
    extraction = output.extraction

    con = get_connection()
    try:
        con.execute(
            """INSERT INTO sessions (
                id, created_at, audio_filename, language, speaker_count,
                transcript, summary, key_topics, decisions, open_questions, context
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id, now, audio_filename, output.language_code,
                speaker_count, transcript, output.summary,
                json.dumps(extraction.key_topics, ensure_ascii=False),
                json.dumps(extraction.decisions, ensure_ascii=False),
                json.dumps(extraction.open_questions, ensure_ascii=False),
                context,
            ),
        )

        if extraction.action_items:
            con.executemany(
                "INSERT INTO action_items (session_id, task, owner, due_date) VALUES (?, ?, ?, ?)",
                [
                    (session_id, item.task, item.owner, item.due_date)
                    for item in extraction.action_items
                ],
            )

        con.commit()
    except Exception as exc:
        raise StorageError(f"Failed to save session: {exc}") from exc
    finally:
        con.close()

    logger.info("Session saved: %s", session_id)
    return session_id


def save_chroma_ref(session_id: str, collection_name: str) -> None:
    con = get_connection()
    try:
        con.execute(
            """INSERT INTO chroma_refs (session_id, collection_name) VALUES (?, ?)
               ON CONFLICT(session_id) DO UPDATE SET collection_name = excluded.collection_name""",
            (session_id, collection_name),
        )
        con.commit()
    except Exception as exc:
        raise StorageError(f"Failed to save Chroma ref: {exc}") from exc
    finally:
        con.close()


def list_sessions(limit: int = 50) -> list[SessionSummary]:
    con = get_connection()
    try:
        rows = con.execute(
            """SELECT id, created_at, audio_filename, language, speaker_count, summary
               FROM sessions ORDER BY created_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    except Exception as exc:
        raise StorageError(f"Failed to list sessions: {exc}") from exc
    finally:
        con.close()

    return [
        SessionSummary(
            id=r["id"], created_at=r["created_at"],
            audio_filename=r["audio_filename"], language=r["language"],
            speaker_count=r["speaker_count"],
            summary=(r["summary"][:200] + "..." if len(r["summary"]) > 200 else r["summary"]),
        )
        for r in rows
    ]


def get_session(session_id: str) -> SessionDetail | None:
    con = get_connection()
    try:
        row = con.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()

        if row is None:
            return None

        action_rows = con.execute(
            "SELECT task, owner, due_date FROM action_items WHERE session_id = ?",
            (session_id,),
        ).fetchall()

        chroma_row = con.execute(
            "SELECT collection_name FROM chroma_refs WHERE session_id = ?",
            (session_id,),
        ).fetchone()

    except Exception as exc:
        raise StorageError(f"Failed to fetch session {session_id}: {exc}") from exc
    finally:
        con.close()

    return SessionDetail(
        id=row["id"], created_at=row["created_at"],
        audio_filename=row["audio_filename"], language=row["language"],
        speaker_count=row["speaker_count"], transcript=row["transcript"],
        summary=row["summary"],
        key_topics=json.loads(row["key_topics"]),
        decisions=json.loads(row["decisions"]),
        action_items=[
            ActionItem(task=r["task"], owner=r["owner"], due_date=r["due_date"])
            for r in action_rows
        ],
        open_questions=json.loads(row["open_questions"]),
        context=row["context"],
        chroma_collection=chroma_row["collection_name"] if chroma_row else None,
    )


def delete_session(session_id: str) -> bool:
    con = get_connection()
    try:
        cursor = con.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        con.commit()
        return cursor.rowcount > 0
    except Exception as exc:
        raise StorageError(f"Failed to delete session {session_id}: {exc}") from exc
    finally:
        con.close()


def save_transcript_file(session_id: str, transcript: str, audio_filename: str) -> Path:
    dest = settings.transcript_dir / f"{session_id}.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    header = f"# Meeting Transcript\n# Source: {audio_filename}\n# Session: {session_id}\n\n"
    dest.write_text(header + transcript, encoding="utf-8")
    return dest
