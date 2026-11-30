
import torch
from torch.nn.utils.rnn import pad_sequence


# ==========================================
# 1. BATCH COLLATION FUNCTION
# ==========================================

def collate_speech_batch(batch):

    """
    Combine multiple speech samples into one batch.

    Each sample comes from SpeechDataset.

    Returns:
        features
        targets
        input_lengths
        target_lengths
        transcripts
    """

    # --------------------------------------
    # Extract individual items
    # --------------------------------------

    features = [
        sample["features"]
        for sample in batch
    ]

    targets = [
        sample["targets"]
        for sample in batch
    ]

    input_lengths = torch.tensor(
        [
            sample["input_length"]
            for sample in batch
        ],
        dtype=torch.long
    )

    target_lengths = torch.tensor(
        [
            sample["target_length"]
            for sample in batch
        ],
        dtype=torch.long
    )

    transcripts = [
        sample["transcript"]
        for sample in batch
    ]

    # --------------------------------------
    # Pad audio features
    # --------------------------------------

    padded_features = pad_sequence(
        features,
        batch_first=True,
        padding_value=0.0
    )

    # Shape:
    # [batch_size, maximum_time, 80]


    # --------------------------------------
    # Concatenate transcript targets
    # --------------------------------------

    concatenated_targets = torch.cat(
        targets,
        dim=0
    )

    # Shape:
    # [total number of transcript tokens]


    # --------------------------------------
    # Return batch
    # --------------------------------------

    return {
        "features": padded_features,
        "targets": concatenated_targets,
        "input_lengths": input_lengths,
        "target_lengths": target_lengths,
        "transcripts": transcripts
    }
