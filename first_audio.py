
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Step 1: Load audio file
audio, sample_rate = librosa.load(
    "dataset/audio/hello.wav",
    sr=16000
)

# Step 2: Display audio information
print("Sample Rate:", sample_rate)
print("Total Samples:", len(audio))

# Step 3: Calculate duration
duration = len(audio) / sample_rate

print("Duration:", duration, "seconds")

# Step 4: Display waveform
plt.figure(figsize=(12, 4))

librosa.display.waveshow(
    audio,
    sr=sample_rate
)

plt.title("Speech Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.show()
