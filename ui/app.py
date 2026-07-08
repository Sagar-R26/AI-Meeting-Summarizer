import gradio as gr

from ui.summarise_tab import build_summarise_tab
from ui.history_tab import build_history_tab
from ui.chat_tab import build_chat_tab


def create_app() -> gr.Blocks:
    with gr.Blocks(title="Meeting Summarizer", analytics_enabled=False) as app:
        gr.Markdown("# Meeting Summarizer\n*Transcribe  Summarize  Ask questions*")

        with gr.Tabs():
            with gr.Tab("Summarize"):
                build_summarise_tab()
            with gr.Tab("History"):
                build_history_tab()
            with gr.Tab("Chat (RAG)"):
                build_chat_tab()

    return app
