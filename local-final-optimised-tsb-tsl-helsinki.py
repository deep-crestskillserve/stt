import gradio as gr
import os
import soundfile as sf
import numpy as np
from faster_whisper import WhisperModel 
import time
from transformers import pipeline

# Initialize Whisper model for CPU
model = WhisperModel("base", device="cpu", compute_type="int8")

# Language code mappings
whisper_lang_map = {
    "English": "en",
    "Spanish": "es",
    "French": "fr",
    "Japanese": "ja",
    "Korean": "ko",
    "Simplified Chinese": "zh",
    "Traditional Chinese": "zh"
}

opus_model_map = {
    "English": None,  # No translation needed if source is English
    "Spanish": "Helsinki-NLP/opus-mt-es-en",
    "French": "Helsinki-NLP/opus-mt-fr-en",
    "Japanese": "Helsinki-NLP/opus-mt-ja-en",
    "Korean": "Helsinki-NLP/opus-mt-ko-en",
    "Simplified Chinese": "Helsinki-NLP/opus-mt-zh-en",
    "Traditional Chinese": "Helsinki-NLP/opus-mt-zh-en"
}

en_to_ja_model = "Helsinki-NLP/opus-mt-en-jap"


def preprocess_audio(audio_file):
    """Preprocess audio to 16kHz mono in-memory to avoid disk I/O."""
    try:
        audio_data, sample_rate = sf.read(audio_file)
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)  # Convert to mono
        if sample_rate != 16000:
            from scipy import signal
            audio_data = signal.resample(audio_data, int(len(audio_data) * 16000 / sample_rate))
        return audio_data
    except Exception as e:
        print(f"Audio preprocessing error: {e}")
        return None

def translate_text_to_english(text, source_lang):
    """Translate text to English using appropriate model."""
    if source_lang == "English":
        return text  # No translation needed

    try:
        model_name = opus_model_map.get(source_lang)
        if model_name:
            translator = pipeline("translation", model=model_name, device=-1)  # device=-1 ensures CPU
            translated = translator(text, max_length=400)[0]['translation_text']
            # translated = translator(text)[0]['translation_text']
            return translated
        else:
            return text  # Fallback: return original text if no model found
    except Exception as e:
        print(f"Translation error: {e}")
        return f"Translation failed: {str(e)}"

def translate_text_to_japanese(text, source_lang):
    """Translate text to Japanese using appropriate model."""
    if source_lang == "Japanese":
        return text  # No translation needed

    try:
        if source_lang == "English":
            translator = pipeline("translation", model=en_to_ja_model, device=-1)  # device=-1 ensures CPU
            translated = translator(text, max_length=400)[0]['translation_text']
            # translated = translator(text)[0]['translation_text']
            return translated
        else:
            # First translate to English, then to Japanese
            english_text = translate_text_to_english(text, source_lang)
            translator_ja = pipeline("translation", model=en_to_ja_model, device=-1)
            translated = translator_ja(english_text, max_length=400)[0]['translation_text']
            # translated = translator_ja(english_text)[0]['translation_text']
            return translated
    except Exception as e:
        print(f"Translation error: {e}")
        return f"Translation failed: {str(e)}"

def translate_text(text, source_lang, target_lang):
    """Translate text from source_lang to target_lang using appropriate model."""
    if target_lang == "None" or source_lang == target_lang:
        return text  # No translation needed
    if target_lang == "English":
        return translate_text_to_english(text, source_lang)
    if target_lang == "Japanese":
        return translate_text_to_japanese(text, source_lang)


def transcribe_audio(audio_file, language, target):
    """Transcribe audio and optionally translate the result."""
    print("Audio file path:", audio_file)
    if not audio_file:
        return "Error: No audio file provided."
    if not os.path.exists(audio_file):
        return f"Error: Audio file {audio_file} does not exist."

    try:
        # Transcription
        lang_code = whisper_lang_map.get(language, "en")
        start_time = time.time()
        
        if audio_file.endswith(('.webm', '.ogg')):
            audio_data = preprocess_audio(audio_file)
            if audio_data is None:
                return "Error: Audio preprocessing failed."
            segments, _ = model.transcribe(audio_data, language=lang_code, beam_size=5)
        else:
            segments, _ = model.transcribe(audio_file, language=lang_code, beam_size=5)
        
        transcription = "".join(segment.text for segment in segments)
        elapsed_time = time.time() - start_time
        
        output = f"Transcription: {transcription.strip()}\n"
        
        # Translation
        if target != "None":
            try:
                start_trans = time.time()
                if language == "English" and target == "English":
                    translated = transcription
                else:
                    translated = translate_text(transcription, language, target)
                elapsed_trans = time.time() - start_trans
                output += f"Translated to {target}: {translated.strip()}\n"
                metadata = f"\n**Metadata:**\nTranscription Time: {elapsed_time:.2f} seconds\nTranslation Time: {elapsed_trans:.2f} seconds"
            except Exception as e:
                output += f"\nTranslation failed: {str(e)}"
                metadata = f"\n**Metadata:**\nTranscription Time: {elapsed_time:.2f} seconds"
        else:
            metadata = f"\n**Metadata:**\nTranscription Time: {elapsed_time:.2f} seconds"
        
        print(metadata)
        return output

    except Exception as e:
        return f"Error during transcription: {str(e)}"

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

    with gr.Blocks(css=custom_css, title="Audio Transcription & Translation") as demo:
        gr.Markdown("# Audio Transcription & Translation", elem_classes="container")
        gr.Markdown("Select source language, optional translation target, and record/upload audio.", elem_classes="container")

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
                target_language = gr.Dropdown(
                    choices=["None", "English", "Japanese"],
                    value="None",
                    label="Translate To",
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
                    label="Output",
                    placeholder="Transcribed and translated text will appear here...",
                    lines=5,
                    elem_classes="output-section"
                )
                transcribe_btn = gr.Button("Transcribe & Translate", elem_classes="gr-button")

        transcribe_btn.click(
            fn=lambda mic, lang, tgt: transcribe_audio(mic, lang, tgt),
            inputs=[mic_audio, language, target_language],
            outputs=[output_text]
        )

        with gr.Accordion("Instructions", open=False):
            gr.Markdown("""
            **How to use:**
            1. Select audio language
            2. Select optional translation target (None for no translation)
            3. Record or upload audio
            4. Click 'Transcribe & Translate'
            
            **Supported formats:** MP3, WAV, M4A, FLAC, OGG, WebM
            """)

    demo.launch(share=False)

if __name__ == "__main__":
    main()