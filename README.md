Audio Transcription Application
This is a Python-based audio transcription application using the Faster Whisper model and Gradio for the user interface. It allows users to transcribe audio files or recordings in multiple languages.
Prerequisites
To run this application, ensure you have the following installed:

Python: Version 3.8 or higher
pip: Python package manager
FFmpeg: Required for audio processing (used by soundfile for certain formats)

Installing FFmpeg

Windows:

Download FFmpeg from ffmpeg.org or a trusted source like gyan.dev.
Extract the downloaded archive.
Add the bin folder (e.g., C:\ffmpeg\bin) to your system's PATH environment variable.


macOS:
brew install ffmpeg


Linux:
sudo apt-get install ffmpeg  # Debian/Ubuntu
sudo yum install ffmpeg      # CentOS/RHEL



Setup Instructions

Clone or Download the Project:

Copy the local-final-optimised.py file to your working directory.


Create a Virtual Environment (recommended):
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate


Install Dependencies:Run the following command to install required Python packages:
pip install gradio faster-whisper soundfile numpy scipy


Verify FFmpeg Installation:Ensure FFmpeg is installed and accessible by running:
ffmpeg -version

If this command fails, revisit the FFmpeg installation steps.


Running the Application

Navigate to the Project Directory:
cd path/to/your/project


Run the Script:
python local-final-optimised.py


Access the Application:

After running the script, a Gradio interface will launch in your default web browser.
Alternatively, copy the provided local URL (e.g., http://127.0.0.1:7860) into your browser.



Using the Application

Select Language:

Choose the audio language from the dropdown (English, Spanish, French, Japanese, Korean, Simplified Chinese, Traditional Chinese).


Record or Upload Audio:

Use the "Record Audio" section to record directly or upload an audio file.
Supported formats: MP3, WAV, M4A, FLAC, OGG, WebM.


Transcribe:

Click the "Transcribe" button to process the audio.
The transcribed text will appear in the "Transcription Output" box.


Instructions:

Expand the "Instructions" accordion in the interface for a quick guide.



Troubleshooting

Audio File Not Found:

Ensure the audio file path is correct and the file exists.
Check that the file format is supported (MP3, WAV, M4A, FLAC, OGG, WebM).


FFmpeg Errors:

Verify FFmpeg is installed and added to your PATH.
Reinstall FFmpeg if necessary.


Transcription Errors:

Ensure the audio file is not corrupted.
Check that the selected language matches the audio content.


Gradio Interface Not Loading:

Ensure port 7860 is not blocked by a firewall.
Try accessing the application using the local or public URL provided in the terminal.



Notes

The application uses the tiny Whisper model optimized for CPU with int8 precision to minimize resource usage.
For better performance on systems with GPUs, you can modify the WhisperModel initialization in the code to use device="cuda" and compute_type="float16".
The application preprocesses .webm and .ogg files to ensure compatibility with the Whisper model.

Support
For issues or questions, please contact [your support contact or email]. Provide details such as error messages, audio file format, and steps to reproduce the issue.