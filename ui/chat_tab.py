import gradio as gr

from core.exceptions import MeetingSummarizerError, RAGError
from core.logger import get_logger
from rag.rag_chain import answer_across_sessions, answer_question
from rag.retriever import retrieve, retrieve_across_sessions
from storage.session_repo import list_sessions

logger = get_logger(__name__)


def _get_session_choices():
    try:
        sessions = list_sessions(limit=30)
        choices = [("All sessions (cross-meeting search)", "__all__")]
        for s in sessions:
            label = f"{s.created_at[:16].replace('T', ' ')}  [{s.language}]  {s.audio_filename}"
            choices.append((label, s.id))
        return choices
    except Exception as exc:
        logger.warning("Could not load session list: %s", exc)
        return [("All sessions (cross-meeting search)", "__all__")]


def build_chat_tab():
    gr.Markdown("## Ask questions about your meetings")

    with gr.Row():
        session_dropdown = gr.Dropdown(
            label="Meeting session",
            choices=_get_session_choices(),
            value="__all__",
            interactive=True,
            scale=4,
        )
        refresh_sessions_btn = gr.Button("Refresh", variant="secondary", scale=1)

    question_input = gr.Textbox(
        label="Your question",
        placeholder="e.g. What was decided about the project deadline?",
        lines=2,
    )

    with gr.Row():
        ask_btn = gr.Button("Ask", variant="primary", scale=3)
        clear_btn = gr.Button("Clear", variant="secondary", scale=1)

    answer_output = gr.Textbox(label="Answer", interactive=False, lines=8, max_lines=20)

    sources_display = gr.Textbox(
        label="Source excerpts used", interactive=False, lines=5, max_lines=10
    )

    error_display = gr.Textbox(label="Error", interactive=False, visible=False, lines=2)

    def on_refresh():
        return gr.update(choices=_get_session_choices())

    def on_clear():
        return "", "", "", gr.update(visible=False)

    def on_ask(session_value: str, question: str):
        question = question.strip()
        if not question:
            return "", "", "Please enter a question.", gr.update(visible=False)

        try:
            if session_value == "__all__":
                sessions = list_sessions(limit=30)
                sids = [s.id for s in sessions]
                chunks = retrieve_across_sessions(sids, question)
            else:
                chunks = retrieve(session_value, question)

            sources_text = "\n\n---\n\n".join(
                f"[Excerpt {i+1}]\n{c['text']}"
                for i, c in enumerate(chunks)
            ) or "No relevant excerpts found."

            if session_value == "__all__":
                sessions = list_sessions(limit=30)
                sids = [s.id for s in sessions]
                answer = answer_across_sessions(question, sids)
            else:
                answer = answer_question(question, session_value)

            return sources_text, answer, "", gr.update(visible=False)

        except (RAGError, MeetingSummarizerError) as exc:
            return "", "", str(exc), gr.update(visible=True)
        except Exception as exc:
            return "", "", f"Error: {exc}", gr.update(visible=True)

    refresh_sessions_btn.click(fn=on_refresh, outputs=session_dropdown)

    clear_btn.click(fn=on_clear, outputs=[question_input, sources_display, answer_output, error_display])

    ask_btn.click(
        fn=on_ask,
        inputs=[session_dropdown, question_input],
        outputs=[sources_display, answer_output, error_display, error_display],
    )

    question_input.submit(
        fn=on_ask,
        inputs=[session_dropdown, question_input],
        outputs=[sources_display, answer_output, error_display, error_display],
    )
