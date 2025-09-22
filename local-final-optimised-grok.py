import gradio as gr
import os
import soundfile as sf
import numpy as np
from faster_whisper import WhisperModel

model = WhisperModel("tiny", device="cpu", compute_type="int8")

def preprocess_audio(audio_file):
    """Preprocess audio to 16kHz mono in-memory to avoid disk I/O."""
    try:
        audio_data, sample_rate = sf.read(audio_file)
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)
        if sample_rate != 16000:
            from scipy import signal
            audio_data = signal.resample(audio_data, int(len(audio_data) * 16000 / sample_rate))
        return audio_data
    except Exception as e:
        print(f"Audio preprocessing error: {e}")
        return None

def transcribe_audio(audio_file, language):
    print("Audio file path:", audio_file)
    if not audio_file:
        return "Error: No audio file provided."
    if not os.path.exists(audio_file):
        return f"Error: Audio file {audio_file} does not exist."

    try:
        language_map = {
            "English": "en",
            "Spanish": "es",
            "French": "fr",
            "Japanese": "ja",
            "Korean": "ko",
            "Simplified Chinese": "zh",
            "Traditional Chinese": "zh"
        }
        lang_code = language_map.get(language, "en")

        if audio_file.endswith('.webm') or audio_file.endswith('.ogg'):
            audio_data = preprocess_audio(audio_file)
            if audio_data is None:
                return "Error: Audio preprocessing failed."
            segments, _ = model.transcribe(audio_data, language=lang_code, beam_size=5)
            return "".join(segment.text for segment in segments)
        else:
            segments, _ = model.transcribe(audio_file, language=lang_code, beam_size=5)
            return "".join(segment.text for segment in segments)

    except Exception as e:
        return f"Transcription error: {str(e)}"

def show_file_info(audio_file):
    """Display file information or status."""
    if audio_file:
        try:
            size = os.path.getsize(audio_file) / (1024 * 1024)  # MB
            duration_info = ""
            try:
                data, sr = sf.read(audio_file)
                duration = len(data) / sr
                duration_info = f", Duration: {duration:.1f}s"
            except:
                pass
            return f"<div class='status-indicator status-ready'>📁 File loaded: {size:.1f}MB{duration_info}</div>"
        except:
            return "<div class='status-indicator status-ready'>📁 File loaded</div>"
    return "<div class='status-indicator status-ready'>✅ Ready for transcription</div>"

def main():
    custom_css = """
    body {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .gradio-container {
        max-width: 1000px;
        margin: 0 auto;
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
    }
    .container {
        padding: 20px;
        margin: 10px 0;
    }
    .title {
        text-align: center;
        color: #2c3e50;
        font-size: 2.5em;
        font-weight: 300;
        margin-bottom: 10px;
    }
    .subtitle {
        text-align: center;
        color: #7f8c8d;
        font-size: 1.2em;
        margin-bottom: 30px;
    }
    .gr-button-primary {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 12px 24px;
        font-size: 16px;
        font-weight: 500;
        cursor: pointer;
        transition: all 0.3s ease;
    }
    .gr-button-primary:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    .gr-textbox textarea {
        border-radius: 10px;
        border: 2px solid #e1e8ed;
        font-family: 'Courier New', monospace;
    }
    .gr-dropdown {
        border-radius: 10px;
    }
    .status-indicator {
        padding: 10px;
        border-radius: 8px;
        margin: 10px 0;
        text-align: center;
        font-weight: 500;
    }
    .status-ready {
        background: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }
    .language-label {
        color: #2c3e50;
        font-size: 16px;
        font-weight: 500;
        margin-bottom: 10px;
    }
    """

    with gr.Blocks(css=custom_css, title="🎙️ Audio Transcription", theme=gr.themes.Soft()) as demo:
        gr.HTML("<div class='title'>🎙️ Audio Transcription</div>")
        gr.HTML("<div class='subtitle'>Convert speech to text with ease</div>")

        with gr.Row(elem_classes="container"):
            with gr.Column(scale=1):
                language = gr.Dropdown(
                    choices=[
                        "English",
                        "Spanish",
                        "French",
                        "Japanese",
                        "Korean",
                        "Simplified Chinese",
                        "Traditional Chinese"
                    ],
                    value="English",
                    label="🌐 Audio Language",
                    info="Select the language of the audio",
                    elem_classes="language-label"
                )
                status = gr.HTML(
                    "<div class='status-indicator status-ready'>✅ Ready for transcription</div>",
                    label="Status"
                )

            with gr.Column(scale=2):
                mic_audio = gr.Audio(
                    type="filepath",
                    label="🎤 Record or Upload Audio",
                    elem_classes="input-section"
                )
                gr.Markdown("Supports MP3, WAV, M4A, FLAC, OGG, WebM")

            with gr.Column(scale=3):
                output_text = gr.Textbox(
                    label="📝 Transcription Output",
                    placeholder="Transcribed text will appear here...",
                    lines=3,
                    max_lines=10,
                    show_copy_button=True,
                    elem_classes="output-section"
                )
                transcribe_btn = gr.Button(
                    "🚀 Transcribe",
                    variant="primary",
                    size="lg",
                    elem_classes="gr-button-primary"
                )

        # Update status when audio is uploaded
        mic_audio.change(show_file_info, inputs=[mic_audio], outputs=[status])

        transcribe_btn.click(
            fn=lambda mic, lang: transcribe_audio(mic, lang),
            inputs=[mic_audio, language],
            outputs=[output_text]
        )

        with gr.Accordion("📋 Instructions", open=False):
            gr.Markdown("""
            ### How to use:
            1. **Select Language**: Choose the language of the audio
            2. **Record/Upload Audio**: Use the audio component to record or upload a file
            3. **Transcribe**: Click the 'Transcribe' button to get the text
            
            ### Supported formats:
            - MP3, WAV, M4A, FLAC, OGG, WebM
            """)

    demo.launch(share=False)

if __name__ == "__main__":
    main()