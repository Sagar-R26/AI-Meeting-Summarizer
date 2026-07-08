import gradio as gr


def audio_upload() -> gr.Audio:
    return gr.Audio(type="filepath", label="Upload meeting audio")


def context_box() -> gr.Textbox:
    return gr.Textbox(
        label="Context (optional)",
        placeholder="e.g. 'Q3 budget review with the engineering team'",
        lines=2,
    )


def progress_box() -> gr.Textbox:
    return gr.Textbox(label="Pipeline progress", interactive=False, lines=4)


def summary_box() -> gr.Textbox:
    return gr.Textbox(label="Executive summary", interactive=False, lines=6)


def decisions_box() -> gr.Textbox:
    return gr.Textbox(label="Decisions", interactive=False, lines=5)


def action_items_box() -> gr.Textbox:
    return gr.Textbox(label="Action items", interactive=False, lines=6)


def open_questions_box() -> gr.Textbox:
    return gr.Textbox(label="Open questions", interactive=False, lines=4)


def transcript_box() -> gr.Textbox:
    return gr.Textbox(label="Full transcript", interactive=False, lines=12, max_lines=30)


def language_badge() -> gr.Textbox:
    return gr.Textbox(label="Language", interactive=False, max_lines=1)


def speaker_badge() -> gr.Textbox:
    return gr.Textbox(label="Segments", interactive=False, max_lines=1)


def transcript_download() -> gr.File:
    return gr.File(label="Download transcript (.txt)", interactive=False)


def session_list_box() -> gr.Textbox:
    return gr.Textbox(label="Recent sessions", interactive=False, lines=10, max_lines=15)


def session_id_input() -> gr.Textbox:
    return gr.Textbox(label="Session ID", placeholder="Paste a session ID...", scale=3)
