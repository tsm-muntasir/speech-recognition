
import numpy as np
import librosa


# =====================================
# Audio preprocessing configuration
# =====================================

SAMPLE_RATE = 16000

N_FFT = 400
HOP_LENGTH = 160
WIN_LENGTH = 400
N_MELS = 80

EPSILON = 1e-5


# =====================================
# Main feature extraction function
# =====================================

def extract_features(audio_path):

    # 1. Load audio and convert to mono, 16 kHz
    audio, sample_rate = librosa.load(
        str(audio_path),
        sr=SAMPLE_RATE,
        mono=True
    )

    # 2. Generate Mel Spectrogram
    mel_spectrogram = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )

    # 3. Convert power values to decibels
    log_mel = librosa.power_to_db(
        mel_spectrogram,
        ref=np.max
    )

    # 4. Change shape from (80, time) to (time, 80)
    features = log_mel.T

    # 5. Calculate mean and standard deviation
    mean = np.mean(
        features,
        axis=0,
        keepdims=True
    )

    std = np.std(
        features,
        axis=0,
        keepdims=True
    )

    # 6. Normalize each Mel feature dimension
    normalized_features = (
        features - mean
    ) / np.maximum(std, EPSILON)

    # 7. Return normalized features
    return normalized_features.astype(np.float32)
