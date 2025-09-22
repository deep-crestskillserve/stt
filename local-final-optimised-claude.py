import gradio as gr
import os
import soundfile as sf
import numpy as np
from faster_whisper import WhisperModel
from functools import lru_cache
import logging
from pathlib import Path
import time
import tempfile

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TranscriptionApp:
    def __init__(self):
        # Use a tiny model for faster processing
        self.model = WhisperModel("tiny", device="cpu", compute_type="int8")
        self.processing = False

        
    @lru_cache(maxsize=32)
    def get_language_code(self, language):
        """Cached language mapping for better performance."""
        language_map = {
            "English": "en",
            "Spanish": "es",
            "French": "fr",
            "German": "de",
            "Italian": "it",
            "Portuguese": "pt",
            "Russian": "ru",
            "Japanese": "ja",
            "Korean": "ko",
            "Arabic": "ar",
            "Hindi": "hi",
            "Simplified Chinese": "zh",
            "Traditional Chinese": "zh",
            "Auto-detect": None
        }
        return language_map.get(language, "en")

    def preprocess_audio(self, audio_file):
        """Enhanced audio preprocessing with better error handling."""
        try:
            # Read audio file
            audio_data, sample_rate = sf.read(audio_file)
            
            # Convert to mono if stereo
            if len(audio_data.shape) > 1:
                audio_data = np.mean(audio_data, axis=1)
            
            # Resample to 16kHz if needed
            if sample_rate != 16000:
                try:
                    from scipy import signal
                    audio_data = signal.resample(audio_data, int(len(audio_data) * 16000 / sample_rate))
                except ImportError:
                    logger.warning("scipy not available, using basic resampling")
                    # Basic resampling fallback
                    step = sample_rate / 16000
                    indices = np.arange(0, len(audio_data), step).astype(int)
                    audio_data = audio_data[indices]
            
            # Normalize audio
            audio_data = audio_data.astype(np.float32)
            if np.max(np.abs(audio_data)) > 0:
                audio_data = audio_data / np.max(np.abs(audio_data)) * 0.95
                
            return audio_data
            
        except Exception as e:
            logger.error(f"Audio preprocessing error: {e}")
            return None

    def validate_audio_file(self, audio_file):
        """Validate audio file before processing."""
        if not audio_file:
            return False, "No audio file provided."
        
        if not os.path.exists(audio_file):
            return False, f"Audio file {audio_file} does not exist."
        
        # Check file size (limit to 100MB)
        file_size = os.path.getsize(audio_file) / (1024 * 1024)  # MB
        if file_size > 100:
            return False, f"File too large ({file_size:.1f}MB). Maximum size is 100MB."
        
        # Check file extension
        allowed_extensions = {'.mp3', '.wav', '.m4a', '.flac', '.ogg', '.webm', '.mp4'}
        file_ext = Path(audio_file).suffix.lower()
        if file_ext not in allowed_extensions:
            return False, f"Unsupported file format: {file_ext}"
        
        return True, "Valid"

    def transcribe_audio_with_progress(self, audio_file, language, progress=gr.Progress()):
        """Enhanced transcription with progress tracking and processing time."""
        if self.processing:
            return "Another transcription is in progress. Please wait.", None
        
        self.processing = True
        start_time = time.time()
        
        try:
            # Validate input
            is_valid, message = self.validate_audio_file(audio_file)
            if not is_valid:
                return f"Error: {message}", None
            
            progress(0.1, desc="Validating audio file...")
            
            lang_code = self.get_language_code(language)
            logger.info(f"Starting transcription for {audio_file} in language: {language}")
            
            progress(0.2, desc="Preprocessing audio...")
            
            # Handle different audio formats
            if audio_file.lower().endswith(('.webm', '.ogg', '.mp4')):
                audio_data = self.preprocess_audio(audio_file)
                if audio_data is None:
                    return "Error: Audio preprocessing failed.", None
                
                progress(0.5, desc="Transcribing audio...")
                segments, info = self.model.transcribe(
                    audio_data, 
                    language=lang_code,
                    beam_size=5,
                    best_of=5,
                    temperature=0.0,
                    condition_on_previous_text=False
                )
            else:
                progress(0.3, desc="Transcribing audio...")
                segments, info = self.model.transcribe(
                    audio_file,
                    language=lang_code,
                    beam_size=5,
                    best_of=5,
                    temperature=0.0,
                    condition_on_previous_text=False
                )
            
            progress(0.8, desc="Processing results...")
            
            # Collect segments with timestamps
            transcript_parts = []
            for segment in segments:
                transcript_parts.append(segment.text.strip())
            
            transcript = " ".join(transcript_parts).strip()
            
            if not transcript:
                return "No speech detected in the audio file.", None
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Add metadata
            detected_lang = getattr(info, 'language', 'unknown')
            confidence = getattr(info, 'language_probability', 0.0)
            
            result = f"{transcript}\n\n"
            result += f"--- Metadata ---\n"
            result += f"Detected Language: {detected_lang} (confidence: {confidence:.2f})\n"
            result += f"Duration: {getattr(info, 'duration', 'unknown')} seconds\n"
            result += f"Processing Time: {processing_time:.2f} seconds"
            
            # Create a temporary file for download (transcript only, no metadata)
            with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as temp_file:
                temp_file.write(transcript)
                temp_file_path = temp_file.name
            
            progress(1.0, desc="Transcription complete!")
            logger.info("Transcription completed successfully")
            
            return result, temp_file_path
            
        except Exception as e:
            error_msg = f"Transcription error: {str(e)}"
            logger.error(error_msg)
            return error_msg, None
        finally:
            self.processing = False

    def create_interface(self):
        """Create the Gradio interface."""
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
        .status-processing {
            background: #fff3cd;
            color: #856404;
            border: 1px solid #ffeaa7;
        }
        """

        with gr.Blocks(css=custom_css, title="🎙️ Advanced Audio Transcription", theme=gr.themes.Soft()) as demo:
            gr.HTML("<div class='title'>🎙️ Advanced Audio Transcription</div>")
            gr.HTML("<div class='subtitle'>High-quality speech-to-text conversion with multiple language support</div>")
            
            with gr.Row():
                with gr.Column(scale=1):
                    language = gr.Dropdown(
                        choices=[
                            "Auto-detect",
                            "English",
                            "Spanish",
                            "French",
                            "German",
                            "Italian",
                            "Portuguese",
                            "Russian",
                            "Japanese",
                            "Korean",
                            "Arabic",
                            "Hindi",
                            "Simplified Chinese",
                            "Traditional Chinese"
                        ],
                        value="Auto-detect",
                        label="🌐 Audio Language",
                        info="Select the language or use auto-detect"
                    )
                    
                    # Status indicator
                    status = gr.HTML(
                        "<div class='status-indicator status-ready'>✅ Ready for transcription</div>",
                        label="Status"
                    )

                with gr.Column(scale=2):
                    mic_audio = gr.Audio(
                        type="filepath",
                        label="🎤 Record or Upload Audio"
                    )
                    gr.Markdown("Supports MP3, WAV, M4A, FLAC, OGG, WebM (max 100MB)")
                    
                    transcribe_btn = gr.Button(
                        "🚀 Start Transcription",
                        variant="primary",
                        size="lg"
                    )

            with gr.Row():
                output_text = gr.Textbox(
                    label="📝 Transcription Result",
                    placeholder="Transcribed text will appear here with metadata...",
                    lines=8,
                    max_lines=20,
                    show_copy_button=True
                )
                download_file = gr.File(
                    label="📥 Download Transcription",
                    visible=False
                )

            # Real-time file info
            def show_file_info(audio_file):
                if audio_file:
                    try:
                        size = os.path.getsize(audio_file) / (1024 * 1024)  # MB
                        duration_info = ""
                        try:
                            import soundfile as sf
                            data, sr = sf.read(audio_file)
                            duration = len(data) / sr
                            duration_info = f", Duration: {duration:.1f}s"
                        except:
                            pass
                        return f"<div class='status-indicator status-ready'>📁 File loaded: {size:.1f}MB{duration_info}</div>"
                    except:
                        return "<div class='status-indicator status-ready'>📁 File loaded</div>"
                return "<div class='status-indicator status-ready'>✅ Ready for transcription</div>"

            mic_audio.change(show_file_info, inputs=[mic_audio], outputs=[status])

            # Update status during processing
            def update_status_processing():
                return "<div class='status-indicator status-processing'>⏳ Processing audio...</div>"

            def update_status_ready():
                return "<div class='status-indicator status-ready'>✅ Ready for transcription</div>", None

            transcribe_btn.click(
                fn=update_status_processing,
                outputs=[status]
            ).then(
                fn=self.transcribe_audio_with_progress,
                inputs=[mic_audio, language],
                outputs=[output_text, download_file]
            ).then(
                fn=update_status_ready,
                outputs=[status, download_file]
            )

            with gr.Accordion("📋 Instructions & Tips", open=False):
                gr.Markdown("""
                ### How to use:
                1. **Select Language**: Choose your audio language or use auto-detect
                2. **Upload Audio**: Click the audio component to record or upload a file
                3. **Transcribe**: Click the transcription button and wait for results
                4. **Download**: After transcription, download the text file (transcription only, no metadata)
                
                ### Supported Formats:
                - **Audio**: MP3, WAV, M4A, FLAC, OGG, WebM, MP4
                - **Size limit**: 100MB maximum
                
                ### Tips for Best Results:
                - 🎯 Use clear, high-quality audio recordings
                - 🔇 Minimize background noise
                - 🗣️ Speak clearly and at a moderate pace
                - 📱 For phone recordings, use speaker mode or external mic
                - ⏱️ Longer files may take more time to process
                
                ### Features:
                - ✅ Multiple language support with auto-detection
                - 📊 Confidence scores and metadata
                - 🎛️ Advanced Whisper model settings for accuracy
                - 📋 Copy-to-clipboard functionality
                - 🔄 Progress tracking during transcription
                - ⏱️ Processing time display
                - 📥 Downloadable transcription text
                """)

            with gr.Accordion("🔧 Advanced Settings", open=False):
                gr.Markdown("""
                **Current Model**: Whisper Tiny  
                **Processing**: CPU optimized with int8 quantization  
                **Beam Size**: 5 (higher accuracy)  
                **Temperature**: 0.0 (deterministic output)  
                **Audio Processing**: 16kHz mono normalization  
                """)

        return demo

def main():
    app = TranscriptionApp()
    demo = app.create_interface()
    demo.launch(
        share=False,
        server_name="0.0.0.0",  # Allow external connections
        show_error=True,
        favicon_path=None
    )

if __name__ == "__main__":
    main()