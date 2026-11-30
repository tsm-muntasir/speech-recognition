
import torch
import torch.nn as nn

from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)


class SpeechRecognitionLSTM(nn.Module):

    def __init__(
        self,
        input_size=80,
        hidden_size=128,
        num_layers=1,
        num_classes=29
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

        # Fully connected output layer
        self.fc = nn.Linear(
            hidden_size * 2,
            num_classes
        )

    def forward(self, features, input_lengths):

        # Pack sequences to ignore padded audio frames
        packed_features = pack_padded_sequence(
            features,
            input_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        # Pass audio features through LSTM
        packed_output, _ = self.lstm(packed_features)

        # Restore padded batch format
        output, output_lengths = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=features.size(1)
        )

        # Convert LSTM output into character logits
        logits = self.fc(output)

        return logits, output_lengths
