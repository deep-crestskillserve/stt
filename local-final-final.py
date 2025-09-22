import gradio as gr
import whisper
import os
import subprocess
import tempfile

# Preload model once instead of inside function (faster)
model = whisper.load_model("base")

def transcribe_audio(audio_file, language):
    print("Audio file path:", audio_file)  # Debug: Print the file path
    if not audio_file:
        return "Error: No audio file provided."
    if not os.path.exists(audio_file):
        return f"Error: Audio file {audio_file} does not exist."
    
    try:
        # Map display language names to whisper language codes
        language_map = {
            "English": "en",
            "Spanish": "es",
            "French": "fr",
            "Japanese": "ja",
            "Korean": "ko",
            "Simplified Chinese": "zh",
            "Traditional Chinese": "zh"
        }
        
        # Get the language code
        lang_code = language_map.get(language, "en")
        
        # For microphone recordings, sometimes we need to convert the audio format
        if audio_file.endswith('.webm') or audio_file.endswith('.ogg'):
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                temp_path = tmp_file.name
            
            try:
                subprocess.run([
                    'ffmpeg', '-i', audio_file, '-ar', '16000',
                    '-ac', '1', '-c:a', 'pcm_s16le', temp_path, '-y'
                ], check=True, capture_output=True)
                
                result = model.transcribe(temp_path, language=lang_code)
                os.unlink(temp_path)  # Clean up temp file
                return result["text"]
            except subprocess.CalledProcessError as e:
                print(f"FFmpeg conversion failed: {e}")
                result = model.transcribe(audio_file, language=lang_code)
                return result["text"]
        else:
            result = model.transcribe(audio_file, language=lang_code)
            return result["text"]
            
    except Exception as e:
        return f"Transcription error: {str(e)}"

def main():
    # Custom CSS for dark mode and clean layout
    custom_css = """
    body {
        background-color: #1a1a1a;
        color: #e0e0e0;
    }
    .container {
        max-width: 800px;
        margin: 20px auto;
        padding: 20px;
        background: #2a2a2a;
        border-radius: 10px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.5);
    }
    .input-section, .output-section {
        margin: 10px 0;
        padding: 15px;
        background: #333;
        border-radius: 5px;
        text-align: center;
    }
    .gr-button {
        background: #ff4444;
        color: white;
        border: none;
        padding: 10px 20px;
        border-radius: 5px;
        font-size: 16px;
        cursor: pointer;
    }
    .gr-button:hover {
        background: #cc0000;
    }
    .gr-textbox {
        background: #444;
        color: #e0e0e0;
        border: 1px solid #555;
        border-radius: 5px;
    }
    .gr-dropdown {
        background: #444;
        color: #e0e0e0;
        border: 1px solid #555;
        border-radius: 5px;
    }
    .language-label {
        color: #ffffff;
        font-size: 16px;
        font-weight: 500;
        margin-bottom: 10px;
    }
    """

    with gr.Blocks(css=custom_css, title="Audio Transcription") as demo:
        gr.Markdown("# 🎙️ Audio Transcription", elem_classes="container")
        gr.Markdown("Select a language, then record audio or upload file to transcribe.", elem_classes="container")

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
                    label="Audio Language",
                    elem_classes="language-label"
                )

            with gr.Column(scale=1):
                mic_audio = gr.Audio(
                    type="filepath",
                    label="Record Audio",
                    elem_classes="input-section"
                )

            with gr.Column(scale=3):
                output_text = gr.Textbox(
                    label="Transcription Output",
                    placeholder="Transcribed text will appear here...",
                    lines=3,
                    elem_classes="output-section"
                )
                transcribe_btn = gr.Button("Transcribe", elem_classes="gr-button")
            transcribe_btn = gr.Button("Transcribe")
            output_text = gr.Textbox(label="Transcription", placeholder="Transcribed text...", lines=3)

        # Connect the single button to handle microphone input
        transcribe_btn.click(
            fn=lambda mic, lang: transcribe_audio(mic, lang),
            inputs=[mic_audio, language],
            outputs=[output_text]
        )

        # Add usage instructions
        with gr.Accordion("Usage Instructions", open=False):
            gr.Markdown("""
            **How to use:**
            1. Select the language from the dropdown
            2. Record audio using the microphone
            3. Click the 'Transcribe' button
            4. The transcribed text will appear in the output box
            
            **Supported audio formats:** MP3, WAV, M4A, FLAC, OGG, WebM
            
            **Tips for better accuracy:**
            - Speak clearly and at a moderate pace
            - Minimize background noise
            - Ensure good audio quality
            - For file uploads, use uncompressed formats like WAV when possible
            """)

    demo.launch(share=False)
    
if __name__ == "__main__":
    main()