
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset

from preprocessing.text_encoder import (
    load_vocabulary,
    encode_text
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_DIR / "dataset" / "processed"

FEATURE_DIM = 80


# ==========================================
# 2. SPEECH RECOGNITION DATASET
# ==========================================

class SpeechDataset(Dataset):

    def __init__(self, split="train"):

        """
        Load the feature manifest and vocabulary.

        split can be:
            train
            validation
            test
        """

        self.split = split

        # ----------------------------------
        # Load feature CSV
        # ----------------------------------

        self.csv_path = (
            PROCESSED_DIR / f"{split}_features.csv"
        )

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Feature CSV not found: {self.csv_path}"
            )

        self.data = pd.read_csv(self.csv_path)

        if self.data.empty:
            raise ValueError(
                f"{split} feature CSV is empty."
            )

        # ----------------------------------
        # Check required columns
        # ----------------------------------

        required_columns = [
            "feature_path",
            "transcript",
            "num_frames",
            "feature_dim"
        ]

        for column in required_columns:

            if column not in self.data.columns:
                raise ValueError(
                    f"Missing column '{column}' "
                    f"in {self.csv_path}"
                )

        # ----------------------------------
        # Load vocabulary
        # ----------------------------------

        (
            self.char_to_idx,
            self.idx_to_char,
            self.blank_index
        ) = load_vocabulary()

        print(f"{split} dataset loaded.")
        print("Number of recordings:", len(self.data))


    # ======================================
    # 3. DATASET LENGTH
    # ======================================

    def __len__(self):

        return len(self.data)


    # ======================================
    # 4. LOAD ONE TRAINING EXAMPLE
    # ======================================

    def __getitem__(self, index):

        row = self.data.iloc[index]

        # ----------------------------------
        # Get feature file path
        # ----------------------------------

        feature_path = Path(row["feature_path"])

        # Handle relative paths
        if not feature_path.is_absolute():

            feature_path = PROJECT_DIR / feature_path

        if not feature_path.exists():

            raise FileNotFoundError(
                f"Feature file not found: {feature_path}"
            )

        # ----------------------------------
        # Load Mel features
        # ----------------------------------

        features = np.load(feature_path)

        if features.ndim != 2:

            raise ValueError(
                f"Expected 2D features, got "
                f"shape {features.shape}"
            )

        if features.shape[1] != FEATURE_DIM:

            raise ValueError(
                f"Expected {FEATURE_DIM} features, "
                f"got {features.shape[1]}"
            )

        if not np.isfinite(features).all():

            raise ValueError(
                f"Non-finite feature values in {feature_path}"
            )

        features = features.astype(
            np.float32,
            copy=False
        )

        # ----------------------------------
        # Convert features to PyTorch tensor
        # ----------------------------------

        features = torch.from_numpy(features)

        # Shape:
        # [time_frames, 80]


        # ----------------------------------
        # Get transcript
        # ----------------------------------

        transcript = str(row["transcript"])

        if not transcript:

            raise ValueError(
                f"Empty transcript at dataset index {index}"
            )

        # ----------------------------------
        # Encode transcript
        # ----------------------------------

        target = encode_text(
            transcript,
            self.char_to_idx
        )

        if len(target) == 0:

            raise ValueError(
                f"Transcript produced an empty target at index {index}"
            )

        target = torch.tensor(
            target,
            dtype=torch.long
        )

        # ----------------------------------
        # Get sequence lengths
        # ----------------------------------

        input_length = features.shape[0]

        target_length = target.shape[0]

        # ----------------------------------
        # Return one training example
        # ----------------------------------

        return {
            "features": features,
            "targets": target,
            "input_length": input_length,
            "target_length": target_length,
            "transcript": transcript
        }
