import gradio as gr
import requests

API_URL = "http://localhost:8000"


def upload_file(file):
    if file is None:
        return "⚠️ No file selected."
    with open(file.name, "rb") as f:
        response = requests.post(f"{API_URL}/upload", files={"file": f})
    if response.status_code == 200:
        return f"✅ {response.json().get('message', 'Uploaded successfully.')}"
    return f"❌ Upload failed: {response.text}"


def chat(message, history):
    if not message.strip():
        return history, ""
    response = requests.get(f"{API_URL}/ask", params={"query": message})
    if response.status_code != 200:
        answer = f"❌ Server Error: {response.text}"
    else:
        try:
            answer = response.json().get("answer", "No answer returned.")
        except Exception:
            answer = f"❌ Invalid response from server:\n{response.text}"
    history.append((message, answer))
    return history, ""


# ── Custom CSS ────────────────────────────────────────────────────────────────
css = """
/* ── Global ── */
body, .gradio-container {
    font-family: 'Segoe UI', sans-serif;
    background: #0f1117 !important;
    color: #e2e8f0 !important;
}

/* ── Left panel ── */
#left-panel {
    background: #1a1d27;
    border-radius: 16px;
    padding: 20px;
    border: 1px solid #2d3148;
    min-height: 90vh;
}

/* ── Right panel ── */
#right-panel {
    background: #1a1d27;
    border-radius: 16px;
    padding: 20px;
    border: 1px solid #2d3148;
    min-height: 90vh;
    display: flex;
    flex-direction: column;
}

/* ── Title ── */
#main-title {
    text-align: center;
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6366f1, #8b5cf6, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
}

#panel-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #a78bfa;
    margin-bottom: 12px;
}

/* ── Upload status box ── */
#upload-status textarea {
    background: #12151f !important;
    border: 1px solid #2d3148 !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-size: 0.85rem !important;
}

/* ── Chat area ── */
#chatbot {
    flex: 1;
    border-radius: 12px;
    background: #12151f !important;
    border: 1px solid #2d3148 !important;
}

.message.user {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border-radius: 16px 16px 4px 16px !important;
    margin-left: auto !important;
    max-width: 75% !important;
}

.message.bot {
    background: #252837 !important;
    color: #e2e8f0 !important;
    border-radius: 16px 16px 16px 4px !important;
    max-width: 75% !important;
    border: 1px solid #2d3148 !important;
}

/* ── Input row ── */
#msg-input textarea {
    background: #12151f !important;
    border: 1px solid #2d3148 !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    font-size: 0.95rem !important;
}
#msg-input textarea:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 2px rgba(99,102,241,0.3) !important;
}

/* ── Buttons ── */
#send-btn, #upload-btn {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    border-radius: 10px !important;
    color: white !important;
    font-weight: 600 !important;
    transition: opacity 0.2s !important;
}
#send-btn:hover, #upload-btn:hover {
    opacity: 0.85 !important;
}

#clear-btn {
    background: #252837 !important;
    border: 1px solid #2d3148 !important;
    border-radius: 10px !important;
    color: #a78bfa !important;
    font-weight: 600 !important;
}

/* ── File upload drop zone ── */
.upload-box {
    border: 2px dashed #3d4168 !important;
    border-radius: 12px !important;
    background: #12151f !important;
}
"""

# ── Layout ────────────────────────────────────────────────────────────────────
with gr.Blocks(css=css, title="Smart Contract Assistant") as demo:

    gr.Markdown("# 📜 Smart Contract Assistant", elem_id="main-title")

    with gr.Row(equal_height=True):

        # ── LEFT: File Upload ─────────────────────────────────────────────
        with gr.Column(scale=1, elem_id="left-panel"):
            gr.Markdown("### 📂 Upload Documents", elem_id="panel-title")
            file_input = gr.File(
                label="Drag & drop or click to upload",
                file_types=[".pdf", ".txt", ".docx"],
                elem_classes=["upload-box"],
            )
            upload_btn = gr.Button("⬆️ Upload", elem_id="upload-btn")
            upload_status = gr.Textbox(
                label="Status",
                interactive=False,
                lines=3,
                elem_id="upload-status",
            )
            upload_btn.click(upload_file, inputs=file_input, outputs=upload_status)

        # ── RIGHT: Chatbot ────────────────────────────────────────────────
        with gr.Column(scale=2, elem_id="right-panel"):
            gr.Markdown("### 💬 Ask About Your Contract", elem_id="panel-title")
            chatbot = gr.Chatbot(
                label="",
                height=480,
                bubble_full_width=False,
                elem_id="chatbot",
            )
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ask a question about the uploaded contract...",
                    show_label=False,
                    scale=4,
                    elem_id="msg-input",
                )
                send_btn = gr.Button("Send ➤", scale=1, elem_id="send-btn")
            clear_btn = gr.Button("🗑️ Clear Chat", elem_id="clear-btn")

            # Submit on button click or Enter
            send_btn.click(chat, inputs=[msg_input, chatbot], outputs=[chatbot, msg_input])
            msg_input.submit(chat, inputs=[msg_input, chatbot], outputs=[chatbot, msg_input])
            clear_btn.click(lambda: ([], ""), outputs=[chatbot, msg_input])

demo.launch()
