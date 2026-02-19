import librosa
import numpy as np
import whisper
import os

model = whisper.load_model("base")  # CPU-friendly

def transcribe_audio(video_path):
    result = model.transcribe(video_path)
    return result

def compute_audio_energy(video_path):
    y, sr = librosa.load(video_path, sr=None)
    rms = librosa.feature.rms(y=y)[0]
    return float(np.mean(rms))
