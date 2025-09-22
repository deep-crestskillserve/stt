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

def split_into_word_chunks(segment, max_words=3):
    words = segment.text.split()
    chunks = []
    start = segment.start
    end = segment.end
    for i in range(0, len(words), max_words):
        chunk_words = words[i:i+max_words]
        # Estimate timestamp proportionally
        chunk_duration = (end - start) * len(chunk_words) / len(words)
        chunks.append({
            "start": start,
            "end": start + chunk_duration,
            "text": " ".join(chunk_words)
        })
        start += chunk_duration
    return chunks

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

        small_segments = []

        if audio_file.endswith('.webm') or audio_file.endswith('.ogg'):
            audio_data = preprocess_audio(audio_file)
            if audio_data is None:
                return "Error: Audio preprocessing failed."
            segments, _ = model.transcribe(audio_data, language=lang_code, beam_size=5)
            for segment in segments:
                small_segments.extend(split_into_word_chunks(segment, max_words=3))
            
            for seg in small_segments:
                print(f"[{seg['start']:.2f}s -> {seg['end']:.2f}s] {seg['text']}")
    
            return "".join(segment.text for segment in segments)
        else:
            segments, _ = model.transcribe(audio_file, language=lang_code, beam_size=5)
            for segment in segments:
                small_segments.extend(split_into_word_chunks(segment, max_words=3))
    
            for seg in small_segments:
                print(f"[{seg['start']:.2f}s -> {seg['end']:.2f}s] {seg['text']}")
            return "".join(segment.text for segment in segments)
        
        

    except Exception as e:
        return f"Transcription error: {str(e)}"

def main():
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
        gr.Markdown("# Audio Transcription", elem_classes="container")
        gr.Markdown("Select language and record/upload audio.", elem_classes="container")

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

        transcribe_btn.click(
            fn=lambda mic, lang: transcribe_audio(mic, lang),
            inputs=[mic_audio, language],
            outputs=[output_text]
        )

        with gr.Accordion("Instructions", open=False):
            gr.Markdown("""
            **How to use:**
            1. Select language
            2. Record or upload audio
            3. Click 'Transcribe'
            
            **Supported formats:** MP3, WAV, M4A, FLAC, OGG, WebM
            """)

    demo.launch()

if __name__ == "__main__":
    main()