import httpx

from core.config import settings
from core.exceptions import EmbeddingError, OllamaConnectionError
from core.logger import get_logger

logger = get_logger(__name__)

_EMBED_URL = f"{settings.ollama_url}/api/embeddings"
_TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=5.0)


def embed_text(text: str) -> list[float]:
    if not text.strip():
        raise EmbeddingError("Cannot embed empty text.")

    payload = {"model": settings.ollama_embed_model, "prompt": text}

    try:
        response = httpx.post(_EMBED_URL, json=payload, timeout=_TIMEOUT)
    except httpx.ConnectError as exc:
        raise OllamaConnectionError(
            f"Cannot reach Ollama at {settings.ollama_url}. Ensure it is running."
        ) from exc
    except Exception as exc:
        raise EmbeddingError(f"Embedding request failed: {exc}") from exc

    if response.status_code != 200:
        raise EmbeddingError(f"Ollama embedding returned HTTP {response.status_code}: {response.text[:200]}")

    data = response.json()
    embedding = data.get("embedding")
    if not embedding or not isinstance(embedding, list):
        raise EmbeddingError(f"Unexpected embedding response: {str(data)[:200]}")
    return embedding


def embed_batch(texts: list[str]) -> list[list[float]]:
    logger.debug("Embedding %d chunk(s)...", len(texts))
    embeddings = []
    for i, text in enumerate(texts):
        vec = embed_text(text)
        embeddings.append(vec)
        if (i + 1) % 10 == 0:
            logger.debug("Embedded %d / %d chunks", i + 1, len(texts))
    return embeddings
