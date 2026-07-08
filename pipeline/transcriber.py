from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel, decode_audio

from core.config import settings
from core.exceptions import LanguageDetectionError, TranscriptionError
from core.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English", "fr": "French", "ar": "Arabic", "de": "German",
    "es": "Spanish", "it": "Italian", "pt": "Portuguese", "nl": "Dutch",
    "ru": "Russian", "zh": "Chinese", "ja": "Japanese", "ko": "Korean",
}

_MIN_CONFIDENCE = 0.60

_model_cache: dict[str, WhisperModel] = {}


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float


@dataclass
class TranscriptSegment:
    text: str
    start: float
    end: float
    words: list[WordTimestamp] = field(default_factory=list)


@dataclass
class TranscriptionResult:
    segments: list[TranscriptSegment]
    language_code: str
    language_name: str
    confidence: float
    raw_text: str


def _load_model() -> WhisperModel:
    cache_key = f"{settings.whisper_model_size}-{settings.whisper_device}-{settings.whisper_compute_type}"
    if cache_key not in _model_cache:
        logger.info("Loading Whisper model: size=%s device=%s compute_type=%s",
                     settings.whisper_model_size, settings.whisper_device, settings.whisper_compute_type)
        _model_cache[cache_key] = WhisperModel(
            settings.whisper_model_size,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
        )
    return _model_cache[cache_key]


def _detect_language(audio: np.ndarray, model: WhisperModel) -> tuple[str, str, float]:
    result = model.detect_language(audio)
    if isinstance(result, (tuple, list)) and len(result) >= 2 and isinstance(result[0], str) and isinstance(result[1], float):
        detected_code: str = result[0]
        confidence: float = result[1]
    else:
        raise LanguageDetectionError(f"Unexpected detect_language format: {repr(result)[:200]}")

    if confidence < _MIN_CONFIDENCE:
        raise LanguageDetectionError(f"Language confidence too low ({confidence:.0%})")

    language_name = SUPPORTED_LANGUAGES.get(detected_code, detected_code.upper())
    return detected_code, language_name, confidence


def transcribe(audio_path: str | Path) -> TranscriptionResult:
    audio_path = Path(audio_path)
    logger.info("Starting transcription: %s", audio_path.name)

    try:
        model = _load_model()
        audio: np.ndarray = decode_audio(str(audio_path))

        language_code, language_name, confidence = _detect_language(audio, model)

        raw_segments, _ = model.transcribe(
            audio,
            language=language_code,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )

        segments: list[TranscriptSegment] = []
        for seg in raw_segments:
            words = [
                WordTimestamp(word=w.word, start=w.start, end=w.end)
                for w in (seg.words or [])
            ]
            segments.append(TranscriptSegment(
                text=seg.text.strip(), start=seg.start, end=seg.end, words=words,
            ))

    except Exception as exc:
        raise TranscriptionError(f"Transcription failed: {exc}") from exc

    raw_text = " ".join(s.text for s in segments)

    logger.info("Transcription complete: %d segments, language=%s (%.0f%%)",
                len(segments), language_name, confidence * 100)

    return TranscriptionResult(
        segments=segments,
        language_code=language_code,
        language_name=language_name,
        confidence=confidence,
        raw_text=raw_text,
    )
