
import os
import pandas as pd
import torch
import librosa
import numpy as np

from torch.utils.data import Dataset

from .text_encoder import TextEncoder


class SpeechDataset(Dataset):

    def __init__(self, csv_file, audio_dir):

        self.data = pd.read_csv(csv_file)
        self.audio_dir = audio_dir

        self.encoder = TextEncoder()

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        # Get one row from CSV
        row = self.data.iloc[index]

        audio_file = row["audio_file"]
        transcript = row["transcript"]

        # Load audio
        audio_path = os.path.join(
            self.audio_dir,
            audio_file
        )

        audio, sr = librosa.load(
            audio_path,
            sr=16000
        )

        # Extract MFCC
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=13
        )

        # Shape: (features, time) -> (time, features)
        mfcc = mfcc.T

        # Normalize features
        mean = np.mean(mfcc, axis=0)
        std = np.std(mfcc, axis=0)

        mfcc = (mfcc - mean) / np.maximum(std, 1e-8)

        # Encode transcript
        encoded_text = self.encoder.encode(transcript)

        # Convert to PyTorch tensors
        mfcc = torch.tensor(
            mfcc,
            dtype=torch.float32
        )

        encoded_text = torch.tensor(
            encoded_text,
            dtype=torch.long
        )

        return mfcc, encoded_text


if __name__ == "__main__":

    dataset = SpeechDataset(
        csv_file="dataset/transcripts.csv",
        audio_dir="dataset/audio"
    )

    print("Dataset size:", len(dataset))

    if len(dataset) > 0:

        audio, text = dataset[0]

        print("Audio feature shape:", audio.shape)
        print("Encoded transcript:", text)
        print("Audio data type:", audio.dtype)
        print("Text data type:", text.dtype)




def speech_collate_fn(batch):

    # Separate audio and transcript
    audios, transcripts = zip(*batch)

    # Get original audio lengths
    audio_lengths = torch.tensor(
        [audio.shape[0] for audio in audios],
        dtype=torch.long
    )

    # Get transcript lengths
    transcript_lengths = torch.tensor(
        [text.shape[0] for text in transcripts],
        dtype=torch.long
    )

    # Pad audio sequences
    padded_audios = torch.nn.utils.rnn.pad_sequence(
        audios,
        batch_first=True,
        padding_value=0.0
    )

    # Concatenate transcript targets for CTC
    concatenated_targets = torch.cat(transcripts)

    return (
        padded_audios,
        concatenated_targets,
        audio_lengths,
        transcript_lengths
    )




from torch.utils.data import DataLoader

if __name__ == "__main__":

    dataset = SpeechDataset(
        csv_file="dataset/transcripts.csv",
        audio_dir="dataset/audio"
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=speech_collate_fn
    )

    for audios, targets, audio_lengths, target_lengths in loader:

        print("Batch audio shape:", audios.shape)
        print("Combined targets:", targets.shape)
        print("Audio lengths:", audio_lengths)
        print("Target lengths:", target_lengths)

        break
