
import librosa
import numpy as np

def preprocess_audio(audio_path, max_length=500):

    # 1. Load audio
    audio, sr = librosa.load(
        audio_path,
        sr=16000
    )

    # 2. Extract MFCC
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13
    )

    # 3. Change shape
    # From (13, time_steps) to (time_steps, 13)
    mfcc = mfcc.T

    # 4. Normalize
    mean = np.mean(mfcc, axis=0)
    std = np.std(mfcc, axis=0)
    std = np.maximum(std, 1e-8)

    mfcc = (mfcc - mean) / std

    # 5. Record original sequence length
    sequence_length = mfcc.shape[0]

    # 6. Padding or truncation
    if sequence_length < max_length:

        padded = np.zeros(
            (max_length, 13),
            dtype=np.float32
        )

        padded[:sequence_length] = mfcc
        mfcc = padded

    else:
        mfcc = mfcc[:max_length]

    return mfcc, min(sequence_length, max_length)


# Test
features, length = preprocess_audio(
    "dataset/audio/hello.wav"
)

print("Feature shape:", features.shape)
print("Sequence length:", length)
