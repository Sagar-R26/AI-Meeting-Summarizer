import shutil
import subprocess
from pathlib import Path

from core.config import settings
from core.exceptions import AudioProcessingError
from core.logger import get_logger

logger = get_logger(__name__)


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def preprocess_audio(input_path: str | Path) -> Path:
    if not ffmpeg_available():
        raise AudioProcessingError(
            "ffmpeg is not installed. Install it and ensure it is on PATH."
        )

    input_path = Path(input_path)
    if not input_path.exists():
        raise AudioProcessingError(f"Input file not found: {input_path}")

    output_path = input_path.with_stem(input_path.stem + "_converted").with_suffix(".wav")

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(input_path),
        "-ar", str(settings.audio_sample_rate),
        "-ac", str(settings.audio_channels),
        "-sample_fmt", "s16",
        str(output_path),
    ]

    logger.info("Converting audio: %s -> %s", input_path.name, output_path.name)

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise AudioProcessingError(f"Failed to launch ffmpeg: {exc}") from exc

    if result.returncode != 0:
        raise AudioProcessingError(
            f"ffmpeg exited with code {result.returncode}.\n{result.stderr.strip()}"
        )

    logger.info("Audio conversion complete: %s", output_path.name)
    return output_path


def cleanup_audio(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
        logger.debug("Deleted temp audio file: %s", path)
    except OSError as exc:
        logger.warning("Could not delete temp audio file %s: %s", path, exc)
