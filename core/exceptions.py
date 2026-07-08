class MeetingSummarizerError(Exception):
    pass

class AudioProcessingError(MeetingSummarizerError):
    pass

class TranscriptionError(MeetingSummarizerError):
    pass

class DiarizationError(MeetingSummarizerError):
    pass

class LanguageDetectionError(MeetingSummarizerError):
    pass

class SummarizationError(MeetingSummarizerError):
    pass

class OllamaConnectionError(SummarizationError):
    pass

class OutputParsingError(MeetingSummarizerError):
    pass

class StorageError(MeetingSummarizerError):
    pass

class RAGError(MeetingSummarizerError):
    pass

class EmbeddingError(RAGError):
    pass
