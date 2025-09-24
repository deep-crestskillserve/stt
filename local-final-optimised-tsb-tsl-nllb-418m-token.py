import gradio as gr
import os
import soundfile as sf
import numpy as np
from faster_whisper import WhisperModel 
import time
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
import nltk
nltk.data.path.append("./nltk_data")


# Initialize models for CPU
model = WhisperModel("base", device="cpu", compute_type="int8")
trans_model = M2M100ForConditionalGeneration.from_pretrained("facebook/m2m100_418M")
trans_tokenizer = M2M100Tokenizer.from_pretrained("facebook/m2m100_418M")

# Language code mapping for M2M100
language_map = {
    "English": "en",
    "Spanish": "es",
    "French": "fr",
    "Japanese": "ja",
    "Korean": "ko",
    "Simplified Chinese": "zh",
    "Traditional Chinese": "zh"
}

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

def transcribe_audio(audio_file, language, target):
    """Transcribe audio and optionally translate the result."""
    if not audio_file or not os.path.exists(audio_file):
        return f"Error: Audio file {audio_file} does not exist."
    print("Audio file path:", audio_file)
    
    try:
        lang_code = language_map.get(language, "en")

        start_time = time.time()
        if audio_file.endswith(('.webm', '.ogg')):
            audio_data = preprocess_audio(audio_file)
            if audio_data is None:
                return "Error: Audio preprocessing failed."
            segments, _ = model.transcribe(audio_data, language=lang_code, beam_size=5)
        else:
            segments, _ = model.transcribe(audio_file, language=lang_code, beam_size=5)
        
        # Split transcription into sentences
        transcription_sentences = []
        for segment in segments:
            sentences = nltk.tokenize.sent_tokenize(segment.text.strip())
            transcription_sentences.extend(sentences)
        
        transcription = " ".join(transcription_sentences)
        elapsed_time = time.time() - start_time
        
        output = f"Transcription: {transcription.strip()}\n"
        
        if target != "None":
            src_code = language_map.get(language, "en")
            tgt_code = language_map.get(target, "en")
            
            try:
                start_trans = time.time()
                # Translate sentence by sentence
                translated_sentences = []
                for sentence in transcription_sentences:
                    if sentence.strip():  # Skip empty sentences
                        trans_tokenizer.src_lang = src_code
                        encoded = trans_tokenizer(sentence, return_tensors="pt")
                        generated_tokens = trans_model.generate(**encoded, forced_bos_token_id=trans_tokenizer.get_lang_id(tgt_code), max_length=100)
                        translated = trans_tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
                        translated_sentences.append(translated)
                translated = " ".join(translated_sentences)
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