from core.config import settings
from core.exceptions import OllamaConnectionError, SummarizationError
from core.logger import get_logger
from rag.retriever import retrieve, retrieve_across_sessions

logger = get_logger(__name__)

RAG_PROMPT_TEMPLATE = (
    "You are a helpful assistant that answers questions about meeting transcripts.\n"
    "Answer the question using ONLY the provided transcript excerpts as context.\n"
    "If the answer cannot be found in the excerpts, say so clearly.\n\n"
    "Transcript excerpts:\n"
    '"""\n'
    "{context}\n"
    '"""\n\n'
    "Question: {question}\n\n"
    "Answer:"
)


def _build_context(chunks: list[dict]) -> str:
    if not chunks:
        return "No relevant transcript excerpts found."
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        lines.append(f"[Excerpt {i}]\n{chunk['text']}")
    return "\n\n".join(lines)


def _call_ollama(prompt: str) -> str:
    import httpx
    url = f"{settings.ollama_url}/api/generate"
    timeout = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=5.0)
    payload = {"model": settings.ollama_llm_model, "prompt": prompt, "stream": False}

    try:
        response = httpx.post(url, json=payload, timeout=timeout)
    except httpx.ConnectError as exc:
        raise OllamaConnectionError(
            f"Cannot reach Ollama at {settings.ollama_url}. Ensure it is running."
        ) from exc
    except Exception as exc:
        raise SummarizationError(f"Ollama request failed: {exc}") from exc

    if response.status_code != 200:
        raise SummarizationError(f"Ollama returned HTTP {response.status_code}: {response.text[:200]}")

    data = response.json()
    result = data.get("response", "")
    if not result:
        raise SummarizationError("Ollama returned an empty response.")
    return result


def answer_question(question: str, session_id: str) -> str:
    logger.info("RAG question for session %s: %s", session_id, question[:80])
    chunks = retrieve(session_id, question)
    context = _build_context(chunks)
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)
    return _call_ollama(prompt)


def answer_across_sessions(question: str, session_ids: list[str]) -> str:
    logger.info("Cross-session RAG question (%d sessions): %s", len(session_ids), question[:80])
    chunks = retrieve_across_sessions(session_ids, question)
    context = _build_context(chunks)
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)
    return _call_ollama(prompt)
