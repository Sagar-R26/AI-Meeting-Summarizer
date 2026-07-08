from pathlib import Path

import gradio as gr

from core.exceptions import MeetingSummarizerError
from core.logger import get_logger
from pipeline.audio import preprocess_audio, cleanup_audio
from pipeline.transcriber import transcribe
from pipeline.summarizer import extract_structure, generate_summary
from pipeline.output_parser import MeetingOutput
from rag.retriever import build_index
from storage.session_repo import save_session, save_transcript_file
from ui.components import (
    audio_upload, context_box, progress_box, summary_box,
    decisions_box, action_items_box, open_questions_box,
    transcript_box, language_badge, speaker_badge, transcript_download,
)

logger = get_logger(__name__)


def _format_action_items(output: MeetingOutput) -> str:
    items = output.extraction.action_items
    if not items:
        return "None recorded."
    return "\n".join(
        f"- [{item.owner}] {item.task}" + (f"  (due: {item.due_date})" if item.due_date else "")
        for item in items
    )


def _format_decisions(output: MeetingOutput) -> str:
    d = output.extraction.decisions
    return "\n".join(f"- {x}" for x in d) if d else "None recorded."


def _format_open_questions(output: MeetingOutput) -> str:
    q = output.extraction.open_questions
    return "\n".join(f"- {x}" for x in q) if q else "None recorded."


def run_summarise(audio_path: str | None, context: str):
    if audio_path is None:
        yield "Please upload an audio file first.", "", "", "", "", "", "", "", None
        return

    converted_path = None
    progress_log = []
    session_id = None

    def _log(stage, detail=""):
        line = stage + (f" -- {detail}" if detail else "")
        progress_log.append(line)

    try:
        _log("Preprocessing audio...")
        converted_path = preprocess_audio(audio_path)
        yield "\n".join(progress_log), "", "", "", "", "", "", "", None

        _log("Transcribing audio...")
        transcription = transcribe(converted_path)
        _log("Transcription complete", f"Language: {transcription.language_name}")
        yield "\n".join(progress_log), "", "", "", "", "", "", "", None

        segment_count = len(transcription.segments)
        diarized_lines = []
        for i, seg in enumerate(transcription.segments):
            label = f"Speaker {i % 2 + 1}"
            seg.speaker = label
            diarized_lines.append(f"{label}: {seg.text}")
        diarized_transcript = "\n".join(diarized_lines)

        _log("Extracting decisions & action items...")
        extraction = extract_structure(diarized_transcript, context)
        _log("Extraction complete",
             f"{len(extraction.decisions)} decisions, {len(extraction.action_items)} action items")
        yield "\n".join(progress_log), "", "", "", "", "", "", "", None

        _log("Generating summary...")
        summary = generate_summary(extraction)

        output = MeetingOutput(
            summary=summary,
            extraction=extraction,
            language_code=transcription.language_code,
            language_name=transcription.language_name,
        )

        _log("Saving session...")
        session_id = save_session(
            audio_filename=Path(audio_path).name,
            transcript=diarized_transcript,
            output=output,
            speaker_count=segment_count,
            context=context or None,
        )

        transcript_file_path = save_transcript_file(
            session_id=session_id,
            transcript=diarized_transcript,
            audio_filename=Path(audio_path).name,
        )

        try:
            build_index(session_id, diarized_transcript)
        except Exception as exc:
            logger.warning("RAG index build failed (non-fatal): %s", exc)

        _log("Done.")
        yield (
            "\n".join(progress_log),
            output.summary,
            _format_decisions(output),
            _format_action_items(output),
            _format_open_questions(output),
            diarized_transcript,
            f"{transcription.language_name} ({transcription.language_code})",
            str(segment_count),
            str(transcript_file_path),
        )

    except MeetingSummarizerError as exc:
        yield "\n".join(progress_log), "", "", "", "", "", "", "", None
    except Exception as exc:
        logger.error("Pipeline failed: %s", exc)
        yield "\n".join(progress_log) + f"\nError: {exc}", "", "", "", "", "", "", "", None
    finally:
        if converted_path is not None:
            cleanup_audio(converted_path)


def build_summarise_tab():
    gr.Markdown("## Summarise a meeting")

    with gr.Row():
        with gr.Column(scale=2):
            audio_in = audio_upload()
            context_in = context_box()
            submit_btn = gr.Button("Process meeting", variant="primary")
            clear_btn = gr.Button("Clear", variant="secondary")

        with gr.Column(scale=3):
            progress_out = progress_box()
            lang_out = language_badge()
            speaker_out = speaker_badge()

    with gr.Tabs():
        with gr.Tab("Summary"):
            summary_out = summary_box()
        with gr.Tab("Decisions"):
            decisions_out = decisions_box()
        with gr.Tab("Action items"):
            actions_out = action_items_box()
        with gr.Tab("Open questions"):
            questions_out = open_questions_box()
        with gr.Tab("Full transcript"):
            transcript_out = transcript_box()

    download_out = transcript_download()

    outputs = [
        progress_out, summary_out, decisions_out, actions_out,
        questions_out, transcript_out, lang_out, speaker_out, download_out,
    ]

    submit_btn.click(fn=run_summarise, inputs=[audio_in, context_in], outputs=outputs)

    def on_clear():
        return [None, "", "", "", "", "", "", "", None]

    clear_btn.click(fn=on_clear, outputs=outputs)
