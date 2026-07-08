import sys

from core.config import settings
from core.logger import get_logger
from storage.db import init_db
from ui.app import create_app

logger = get_logger(__name__)


def main() -> None:
    settings.ensure_dirs()
    init_db()

    logger.info(
        "Starting Meeting Summarizer  |  model=%s  |  whisper=%s",
        settings.ollama_llm_model,
        settings.whisper_model_size,
    )

    app = create_app()
    app.launch(
        server_name=settings.app_host,
        server_port=settings.app_port,
        debug=settings.debug,
        share=False,
        theme="soft",
    )


if __name__ == "__main__":
    main()
