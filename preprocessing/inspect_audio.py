
from pathlib import Path
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

# 1. Find the project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# 2. Load our training CSV
CSV_PATH = PROJECT_DIR / "dataset" / "processed" / "train.csv"

df = pd.read_csv(CSV_PATH)

# 3. Select the first audio recording
audio_path = Path(df.iloc[0]["audio_path"])
transcript = df.iloc[0]["transcript"]

# 4. Load the audio
audio, sample_rate = sf.read(str(audio_path))

# 5. Calculate audio properties
duration = len(audio) / sample_rate

print("========== AUDIO INFORMATION ==========")

print("Audio file:", audio_path.name)
print("Transcript:", transcript)
print("Sample rate:", sample_rate, "Hz")
print("Number of samples:", len(audio))
print("Duration:", round(duration, 2), "seconds")
print("Audio shape:", audio.shape)

# 6. Display the waveform
# Show only the first 5 seconds
samples_to_show = min(
    len(audio),
    sample_rate * 5
)

time = (
    range(samples_to_show)
)

time_seconds = [
    i / sample_rate for i in time
]

plt.figure(figsize=(12, 4))

plt.plot(
    time_seconds,
    audio[:samples_to_show]
)

plt.title("LibriSpeech Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)

plt.tight_layout()
plt.show()
