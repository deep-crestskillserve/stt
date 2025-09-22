import gradio as gr
import whisper
import os
import subprocess

model = whisper.load_model("base")

def transcribe_audio(audio_file):
    print("Audio file path:", audio_file)  # Debug: Print the file path
    if not audio_file:
        return "Error: No audio file provided."
    if not os.path.exists(audio_file):
        return f"Error: Audio file {audio_file} does not exist."
    try:
        # Verify ffmpeg is accessible
        ffmpeg_path = subprocess.run(
            ["where", "ffmpeg"], capture_output=True, text=True
        ).stdout.strip()
        print("FFmpeg path:", ffmpeg_path)  # Debug: Print ffmpeg location
        result = model.transcribe(audio_file)
        return result["text"]
    except Exception as e:
        return f"Transcription error: {str(e)}"


def main():
    # Define the Gradio interface with live=True to support streaming
    iface = gr.Interface(
        fn=transcribe_audio,
        inputs=gr.Audio(type="filepath", label="Speak into your microphone", streaming=True),
        outputs=gr.Textbox(label="Transcription"),
        title="Audio Transcription App",
        description="Click the microphone button to start recording audio, then submit to transcribe.",
        live=True  # Enable live mode for streaming
    )
    
    iface.launch()


if __name__ == "__main__":
    main()