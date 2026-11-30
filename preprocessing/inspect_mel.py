
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt


# =====================================
# 1. Project configuration
# =====================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = (
    PROJECT_DIR
    / "dataset"
    / "processed"
    / "train.csv"
)

SAMPLE_RATE = 16000

N_FFT = 400
HOP_LENGTH = 160
WIN_LENGTH = 400
N_MELS = 80


# =====================================
# 2. Load one training example
# =====================================

df = pd.read_csv(CSV_PATH)

audio_path = df.iloc[0]["audio_path"]
transcript = df.iloc[0]["transcript"]


# =====================================
# 3. Load and prepare audio
# =====================================

audio, sample_rate = librosa.load(
    audio_path,
    sr=SAMPLE_RATE,
    mono=True
)

duration = len(audio) / sample_rate

print("Original transcript:", transcript)
print("Sample rate:", sample_rate)
print("Audio duration:", round(duration, 2), "seconds")
print("Waveform shape:", audio.shape)


# =====================================
# 4. Calculate Mel Spectrogram
# =====================================

mel_spectrogram = librosa.feature.melspectrogram(
    y=audio,
    sr=sample_rate,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    win_length=WIN_LENGTH,
    n_mels=N_MELS,
    power=2.0
)


# =====================================
# 5. Convert to decibel scale
# =====================================

log_mel_spectrogram = librosa.power_to_db(
    mel_spectrogram,
    ref=np.max
)


# =====================================
# 6. Prepare LSTM input shape
# =====================================

# Current shape: (80, time_frames)
# Required shape: (time_frames, 80)

features = log_mel_spectrogram.T

print("\n========== MEL FEATURES ==========")

print("Mel spectrogram shape:", mel_spectrogram.shape)

print("Log-Mel shape:", log_mel_spectrogram.shape)

print("LSTM feature shape:", features.shape)

print("Number of time frames:", features.shape[0])

print("Features per frame:", features.shape[1])


# =====================================
# 7. Visualize Mel Spectrogram
# =====================================

plt.figure(figsize=(12, 5))

librosa.display.specshow(
    log_mel_spectrogram,
    sr=sample_rate,
    hop_length=HOP_LENGTH,
    x_axis="time",
    y_axis="mel"
)

plt.colorbar(format="%+2.0f dB")

plt.title("Log-Mel Spectrogram")

plt.xlabel("Time")

plt.ylabel("Mel Frequency")

plt.tight_layout()

plt.show()
