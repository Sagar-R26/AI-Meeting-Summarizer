import re

from core.config import settings
from core.exceptions import RAGError
from core.logger import get_logger
from rag.embedder import embed_batch, embed_text
from rag.vector_store import (
    add_chunks,
    collection_exists,
    get_or_create_collection,
    query_collection,
)
from storage.session_repo import save_chroma_ref

logger = get_logger(__name__)

_SPEAKER_TURN_RE = re.compile(r"^(\w+):\s*(.+)$", re.MULTILINE)


def _split_into_chunks(transcript: str) -> list[str]:
    chunk_size = settings.rag_chunk_size
    overlap = settings.rag_chunk_overlap

    turns = [
        (m.group(1), m.group(2).strip())
        for m in _SPEAKER_TURN_RE.finditer(transcript)
    ]

    if not turns:
        return _character_chunks(transcript, chunk_size, overlap)

    blocks: list[str] = []
    current_lines: list[str] = []
    current_len = 0

    for speaker, text in turns:
        line = f"{speaker}: {text}"
        if current_len + len(line) > chunk_size and current_lines:
            blocks.append("\n".join(current_lines))
            current_lines = current_lines[-1:] if overlap > 0 else []
            current_len = sum(len(l) for l in current_lines)
        current_lines.append(line)
        current_len += len(line)

    if current_lines:
        blocks.append("\n".join(current_lines))

    return blocks


def _character_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def build_index(session_id: str, transcript: str) -> str:
    from rag.vector_store import collection_name_for

    col_name = collection_name_for(session_id)

    if collection_exists(session_id):
        logger.info("RAG index already exists for session %s -- skipping.", session_id)
        return col_name

    logger.info("Building RAG index for session %s...", session_id)

    chunks = _split_into_chunks(transcript)
    if not chunks:
        raise RAGError("Transcript produced no chunks -- cannot build index.")

    embeddings = embed_batch(chunks)

    collection = get_or_create_collection(session_id)
    add_chunks(collection, chunks, embeddings, session_id)
    save_chroma_ref(session_id, col_name)

    logger.info("RAG index built: %d chunk(s) stored.", len(chunks))
    return col_name


def retrieve(session_id: str, query: str) -> list[dict]:
    if not collection_exists(session_id):
        raise RAGError(
            f"No RAG index found for session {session_id}."
        )

    query_embedding = embed_text(query)
    collection = get_or_create_collection(session_id)
    return query_collection(collection, query_embedding)


def retrieve_across_sessions(session_ids: list[str], query: str) -> list[dict]:
    query_embedding = embed_text(query)
    all_results: list[dict] = []

    for sid in session_ids:
        if not collection_exists(sid):
            continue
        collection = get_or_create_collection(sid)
        results = query_collection(collection, query_embedding)
        all_results.extend(results)

    all_results.sort(key=lambda r: r["distance"])
    return all_results[: settings.rag_top_k]
