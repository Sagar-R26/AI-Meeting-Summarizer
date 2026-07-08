import gradio as gr

from core.exceptions import StorageError
from core.logger import get_logger
from rag.vector_store import delete_collection
from storage.session_repo import (
    delete_session,
    get_session,
    list_sessions,
    save_transcript_file,
)
from ui.components import session_list_box, session_id_input

logger = get_logger(__name__)


def _format_session_list(sessions):
    if not sessions:
        return "No meetings processed yet."
    lines = []
    for s in sessions:
        lines.append(
            f"- {s.created_at[:16].replace('T', ' ')}  [{s.language}]  "
            f"{s.speaker_count} seg(s) -- {s.audio_filename}\n"
            f"  ID: {s.id}\n  {s.summary[:120]}{'...' if len(s.summary) > 120 else ''}"
        )
    return "\n\n".join(lines)


def _format_session_detail(detail):
    if detail is None:
        e = "Session not found."
        return e, e, e, e, e, e

    decisions = "\n".join(f"- {d}" for d in detail.decisions) or "None recorded."
    actions = "\n".join(
        f"- [{item.owner}] {item.task}" + (f"  (due: {item.due_date})" if item.due_date else "")
        for item in detail.action_items
    ) or "None recorded."
    questions = "\n".join(f"- {q}" for q in detail.open_questions) or "None recorded."
    meta = f"Language: {detail.language} | Segments: {detail.speaker_count} | Created: {detail.created_at[:16].replace('T', ' ')}"
    return detail.summary, decisions, actions, questions, detail.transcript, meta


def build_history_tab():
    gr.Markdown("## Past meetings")

    with gr.Row():
        refresh_btn = gr.Button("Refresh list", variant="secondary", scale=1)

    session_list_display = session_list_box()

    gr.Markdown("### Session detail")

    with gr.Row():
        sid_input = session_id_input()
        load_btn = gr.Button("Load", variant="primary", scale=1)
        delete_btn = gr.Button("Delete", variant="stop", scale=1)

    detail_meta = gr.Textbox(label="Session info", interactive=False, max_lines=1)

    with gr.Tabs():
        with gr.Tab("Summary"):
            detail_summary = gr.Textbox(interactive=False, lines=5)
        with gr.Tab("Decisions"):
            detail_decisions = gr.Textbox(interactive=False, lines=5)
        with gr.Tab("Action items"):
            detail_actions = gr.Textbox(interactive=False, lines=6)
        with gr.Tab("Open questions"):
            detail_questions = gr.Textbox(interactive=False, lines=4)
        with gr.Tab("Full transcript"):
            detail_transcript = gr.Textbox(interactive=False, lines=12, max_lines=30)

    download_btn = gr.Button("Prepare transcript download", variant="secondary")
    transcript_file = gr.File(label="Download transcript", interactive=False)
    status_msg = gr.Markdown(visible=False)

    def on_refresh():
        try:
            return _format_session_list(list_sessions())
        except StorageError as exc:
            return f"Error: {exc}"

    def on_load(session_id: str):
        sid = session_id.strip()
        if not sid:
            e = "Please enter a session ID."
            return e, e, e, e, e, e
        try:
            detail = get_session(sid)
            return _format_session_detail(detail) + (gr.update(visible=False),)
        except StorageError as exc:
            msg = f"Error: {exc}"
            return msg, msg, msg, msg, msg, msg, gr.update(visible=False)

    def on_delete(session_id: str):
        sid = session_id.strip()
        if not sid:
            return gr.update(value="Please enter a session ID.", visible=True), ""
        try:
            deleted = delete_session(sid)
            delete_collection(sid)
            if deleted:
                sessions = list_sessions()
                return (
                    gr.update(value=f"Session {sid[:8]}... deleted.", visible=True),
                    _format_session_list(sessions),
                )
            return gr.update(value="Session not found.", visible=True), ""
        except StorageError as exc:
            return gr.update(value=f"Delete failed: {exc}", visible=True), ""

    def on_download(session_id: str):
        sid = session_id.strip()
        if not sid:
            return None
        try:
            detail = get_session(sid)
            if detail is None:
                return None
            path = save_transcript_file(sid, detail.transcript, detail.audio_filename)
            return str(path)
        except Exception as exc:
            logger.warning("Transcript download failed: %s", exc)
            return None

    refresh_btn.click(fn=on_refresh, outputs=session_list_display)

    load_btn.click(
        fn=on_load,
        inputs=sid_input,
        outputs=[detail_summary, detail_decisions, detail_actions,
                 detail_questions, detail_transcript, detail_meta, status_msg],
    )

    delete_btn.click(
        fn=on_delete,
        inputs=sid_input,
        outputs=[status_msg, session_list_display],
    )

    download_btn.click(fn=on_download, inputs=sid_input, outputs=transcript_file)
