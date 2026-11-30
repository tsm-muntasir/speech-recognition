
from pathlib import Path
import pandas as pd
import numpy as np

from preprocessing.audio_features import extract_features


# 1. Find project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# 2. Load training CSV
CSV_PATH = (
    PROJECT_DIR
    / "dataset"
    / "processed"
    / "train.csv"
)

df = pd.read_csv(CSV_PATH)

# 3. Select first recording
audio_path = df.iloc[0]["audio_path"]

# 4. Extract normalized features
features = extract_features(audio_path)

# 5. Display results
print("========== FEATURE INFORMATION ==========")

print("Audio file:", Path(audio_path).name)

print("Feature shape:", features.shape)

print("Data type:", features.dtype)

print("Minimum value:", np.min(features))

print("Maximum value:", np.max(features))

print("Overall mean:", np.mean(features))

print("Overall standard deviation:", np.std(features))

print("All values finite:", np.isfinite(features).all())

print("\nFirst 5 time frames:")

print(features[:5])
