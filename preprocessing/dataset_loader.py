
import os
import pandas as pd
import librosa

# Dataset locations
AUDIO_DIR = "dataset/audio"
CSV_FILE = "dataset/transcripts.csv"

# Load transcript information
df = pd.read_csv(CSV_FILE)

print("Dataset information:")
print(df.head())

# Load audio and transcript pairs
dataset = []

for _, row in df.iterrows():

    audio_path = os.path.join(
        AUDIO_DIR,
        row["audio_file"]
    )

    transcript = row["transcript"]

    # Load audio
    audio, sr = librosa.load(
        audio_path,
        sr=16000
    )

    # Store pair
    dataset.append({
        "audio": audio,
        "transcript": transcript,
        "sample_rate": sr
    })

print("\nTotal recordings:", len(dataset))

# Display first example
if dataset:
    print("Transcript:", dataset[0]["transcript"])
    print("Audio shape:", dataset[0]["audio"].shape)
    print("Sample rate:", dataset[0]["sample_rate"])
