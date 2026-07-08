from pathlib import Path

import chromadb
from chromadb import Collection

from core.config import settings
from core.exceptions import RAGError
from core.logger import get_logger

logger = get_logger(__name__)

_client: chromadb.ClientAPI | None = None


def _get_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        chroma_path = settings.chroma_path
        chroma_path.mkdir(parents=True, exist_ok=True)
        logger.info("Initialising ChromaDB at: %s", chroma_path)
        _client = chromadb.PersistentClient(path=str(chroma_path))
    return _client


def collection_name_for(session_id: str) -> str:
    return f"session_{session_id.replace('-', '')}"


def get_or_create_collection(session_id: str) -> Collection:
    name = collection_name_for(session_id)
    try:
        collection = _get_client().get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception as exc:
        raise RAGError(f"Failed to get/create collection '{name}': {exc}") from exc
    return collection


def add_chunks(
    collection: Collection,
    chunks: list[str],
    embeddings: list[list[float]],
    session_id: str,
) -> None:
    if len(chunks) != len(embeddings):
        raise RAGError(
            f"Chunks ({len(chunks)}) and embeddings ({len(embeddings)}) count mismatch."
        )

    ids = [f"{session_id}_{i}" for i in range(len(chunks))]
    metadatas = [{"session_id": session_id, "chunk_index": i} for i in range(len(chunks))]

    try:
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )
    except Exception as exc:
        raise RAGError(f"Failed to add chunks to ChromaDB: {exc}") from exc

    logger.debug("Added %d chunk(s) to collection %s.", len(chunks), collection.name)


def query_collection(
    collection: Collection,
    query_embedding: list[float],
    top_k: int | None = None,
) -> list[dict]:
    k = top_k or settings.rag_top_k

    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        raise RAGError(f"ChromaDB query failed: {exc}") from exc

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    return [
        {
            "text": doc,
            "session_id": meta.get("session_id", ""),
            "chunk_index": meta.get("chunk_index", -1),
            "distance": dist,
        }
        for doc, meta, dist in zip(documents, metadatas, distances)
    ]


def delete_collection(session_id: str) -> None:
    name = collection_name_for(session_id)
    try:
        _get_client().delete_collection(name)
        logger.info("Deleted ChromaDB collection: %s", name)
    except Exception as exc:
        logger.warning("Could not delete collection %s: %s", name, exc)


def collection_exists(session_id: str) -> bool:
    name = collection_name_for(session_id)
    try:
        col = _get_client().get_collection(name)
        return col.count() > 0
    except Exception:
        return False
