
import torch
import librosa
import numpy as np

from models.lstm_model import SpeechRecognitionModel
from preprocessing.text_encoder import TextEncoder, greedy_ctc_decode


# --------------------------------------------------
# 1. DEVICE CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = "models/speech_model.pth"
SAMPLE_RATE = 16000
N_MFCC = 13


# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

def load_model():

    model = SpeechRecognitionModel().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    model.eval()

    return model


# --------------------------------------------------
# 3. AUDIO PREPROCESSING
# --------------------------------------------------

def preprocess_audio(audio_path):

    # Load audio and resample to 16 kHz
    audio, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE
    )

    if len(audio) == 0:
        raise ValueError("Audio file is empty.")

    # Extract MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC
    ).T

    # Normalize features
    mean = np.mean(mfcc, axis=0)
    std = np.std(mfcc, axis=0)

    mfcc = (mfcc - mean) / np.maximum(std, 1e-8)

    # Convert to PyTorch tensor
    features = torch.tensor(
        mfcc,
        dtype=torch.float32
    ).unsqueeze(0)

    features = features.to(DEVICE)

    return features


# --------------------------------------------------
# 4. SPEECH PREDICTION
# --------------------------------------------------

def predict(audio_path):

    print("\nLoading audio...")

    features = preprocess_audio(audio_path)

    print("Audio shape:", features.shape)

    # Load model
    model = load_model()

    # Get predictions
    with torch.no_grad():

        input_lengths = torch.tensor(
            [features.shape[1]],
            dtype=torch.long
        )

        outputs, output_lengths = model(
            features,
            input_lengths
        )

        predictions = outputs[0].argmax(dim=-1)

        # Keep only valid output frames
        predictions = predictions[:output_lengths[0]]

    # --------------------------------------------------
    # 5. PREDICTION DIAGNOSTICS
    # --------------------------------------------------

    print("\n========== MODEL DIAGNOSTICS ==========")

    print("Input shape:", features.shape)
    print("Output shape:", outputs.shape)
    print("Output lengths:", output_lengths)

    unique_tokens, counts = torch.unique(
        predictions,
        return_counts=True
    )

    print("\nToken distribution:")

    for token, count in zip(unique_tokens, counts):

        print(
            f"Token ID {token.item()}: "
            f"{count.item()} times"
        )

    print("\nRaw predicted token IDs:")
    print(predictions.cpu().tolist())

    # --------------------------------------------------
    # 6. CTC DECODING
    # --------------------------------------------------

    encoder = TextEncoder()

    decoded_ids = greedy_ctc_decode(
        predictions.cpu().tolist(),
        blank_id=0
    )

    recognized_text = encoder.decode(decoded_ids)

    print("\n========== RECOGNITION RESULT ==========")

    print("Recognized speech:", recognized_text)

    if not recognized_text.strip():

        print("\nWARNING:")
        print("The model produced an empty transcription.")
        print("Check the training process and token distribution.")

    print("========================================\n")

    return recognized_text


# --------------------------------------------------
# 7. MAIN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":

    # Change this path to your test audio file
    AUDIO_PATH = "dataset/audio/audio_001.wav"

    predict(AUDIO_PATH)
