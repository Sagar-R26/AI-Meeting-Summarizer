import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Settings:
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_llm_model: str = os.getenv("OLLAMA_LLM_MODEL", "llama3.2")
    ollama_embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

    whisper_model_size: str = os.getenv("WHISPER_MODEL_SIZE", "small")
    whisper_device: str = os.getenv("WHISPER_DEVICE", "cpu")
    whisper_compute_type: str = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

    app_host: str = os.getenv("APP_HOST", "0.0.0.0")
    app_port: int = int(os.getenv("APP_PORT", "7860"))
    debug: bool = os.getenv("DEBUG", "false").lower() == "true"

    db_path: Path = Path(os.getenv("DB_PATH", "data/meetings.db"))
    chroma_path: Path = Path(os.getenv("CHROMA_PATH", "data/chroma"))
    transcript_dir: Path = Path(os.getenv("TRANSCRIPT_DIR", "data/transcripts"))

    rag_chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "500"))
    rag_chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "50"))
    rag_top_k: int = int(os.getenv("RAG_TOP_K", "4"))

    audio_sample_rate: int = 16000
    audio_channels: int = 1

    def ensure_dirs(self) -> None:
        for path in (self.db_path.parent, self.chroma_path, self.transcript_dir):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
