
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# 1. Load audio
audio, sr = librosa.load(
    "dataset/audio/hello.wav",
    sr=16000
)

# 2. Extract 13 MFCC coefficients
mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sr,
    n_mfcc=13
)

# 3. Display shapes
print("Audio shape:", audio.shape)
print("MFCC shape:", mfcc.shape)

# 4. Display MFCC values
print("\nMFCC values:")
print(mfcc)

# 5. Visualize MFCC
plt.figure(figsize=(12, 5))

librosa.display.specshow(
    mfcc,
    x_axis="time",
    sr=sr
)

plt.colorbar(format="%+2.0f")
plt.title("MFCC Features")

plt.tight_layout()
plt.show()
