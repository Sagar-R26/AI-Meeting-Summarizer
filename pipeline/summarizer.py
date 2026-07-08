import json

import httpx

from core.config import settings
from core.exceptions import OllamaConnectionError, SummarizationError
from core.logger import get_logger
from pipeline.output_parser import MeetingExtraction, parse_extraction

logger = get_logger(__name__)

_OLLAMA_GENERATE_URL = f"{settings.ollama_url}/api/generate"
_TIMEOUT = httpx.Timeout(connect=10.0, read=1800.0, write=30.0, pool=5.0)

EXTRACTION_PROMPT = (
    "You are an expert meeting analyst. Given the meeting transcript below, extract structured information.\n\n"
    "Return ONLY a valid JSON object - no markdown fences, no explanation, no preamble.\n"
    'The JSON must follow this exact schema:\n'
    '{{\n'
    '  "key_topics": ["<topic>", ...],\n'
    '  "decisions": ["<decision made during the meeting>", ...],\n'
    '  "action_items": [\n'
    '    {{"task": "<what needs to be done>", "owner": "<person responsible or Unassigned>", "due_date": "<due date or null>"}}\n'
    '  ],\n'
    '  "open_questions": ["<unresolved question>", ...]\n'
    '}}\n\n'
    "If a category has no entries, use an empty list [].\n\n"
    "Meeting transcript:\n"
    '"""\n'
    "{transcript}\n"
    '"""\n\n'
    "User context:\n"
    '"""\n'
    "{context}"
    '"""'
)

SUMMARY_PROMPT = (
    "You are an expert meeting analyst. Using the structured meeting data below, "
    "write a concise executive summary (3-5 sentences).\n\n"
    "Focus on: what was discussed, what was decided, and what the next steps are. "
    "Synthesise the information into clear, flowing prose.\n\n"
    "Structured meeting data:\n"
    "{structured_data}"
)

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

_MAX_TRANSCRIPT_CHARS = 24000


def _truncate_transcript(transcript: str) -> str:
    if len(transcript) <= _MAX_TRANSCRIPT_CHARS:
        return transcript
    truncated = transcript[:_MAX_TRANSCRIPT_CHARS]
    last_newline = truncated.rfind("\n")
    if last_newline > _MAX_TRANSCRIPT_CHARS * 0.8:
        truncated = truncated[:last_newline]
    note = "\n\n[Transcript truncated to fit model context window]"
    logger.warning("Transcript truncated from %d to %d chars", len(transcript), len(truncated))
    return truncated + note


def _call_ollama(prompt: str) -> str:
    payload = {
        "model": settings.ollama_llm_model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_ctx": 8192},
    }
    try:
        response = httpx.post(_OLLAMA_GENERATE_URL, json=payload, timeout=_TIMEOUT)
    except httpx.ConnectError as exc:
        raise OllamaConnectionError(
            f"Cannot reach Ollama at {settings.ollama_url}. Ensure it is running."
        ) from exc
    except Exception as exc:
        raise SummarizationError(f"Ollama request failed: {exc}") from exc

    if response.status_code != 200:
        raise SummarizationError(f"Ollama returned HTTP {response.status_code}: {response.text[:300]}")

    data = response.json()
    result = data.get("response", "")
    if not result:
        raise SummarizationError("Ollama returned an empty response.")
    return result


def extract_structure(transcript: str, context: str | None = None) -> MeetingExtraction:
    logger.info("Extracting structured data from transcript")
    safe_transcript = _truncate_transcript(transcript)
    user_prompt = EXTRACTION_PROMPT.format(
        transcript=safe_transcript,
        context=context or "None provided",
    )
    raw = _call_ollama(user_prompt)
    return parse_extraction(raw)


def generate_summary(extraction: MeetingExtraction) -> str:
    logger.info("Generating narrative summary")
    structured_data = extraction.model_dump_json(indent=2)
    user_prompt = SUMMARY_PROMPT.format(structured_data=structured_data)
    return _call_ollama(user_prompt)


def answer_rag_question(question: str, context: str) -> str:
    logger.info("Answering RAG question")
    user_prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)
    return _call_ollama(user_prompt)
