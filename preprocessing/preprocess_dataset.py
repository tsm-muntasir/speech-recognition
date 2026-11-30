
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing.audio_features import extract_features


# ==========================================
# 1. Project configuration
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_DIR / "dataset" / "processed"

FEATURE_DIR = PROCESSED_DIR / "features"

SPLITS = [
    "train",
    "validation",
    "test"
]


# ==========================================
# 2. Process one dataset split
# ==========================================

def process_split(split_name):

    print("\n" + "=" * 55)
    print("Processing:", split_name)
    print("=" * 55)

    # Original CSV
    csv_path = PROCESSED_DIR / f"{split_name}.csv"

    if not csv_path.exists():
        print("WARNING: CSV not found:", csv_path)
        return

    # Load original dataset
    df = pd.read_csv(csv_path)

    # Create feature output directory
    split_feature_dir = FEATURE_DIR / split_name

    split_feature_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    processed_records = []
    failed_records = 0

    total_records = len(df)

    # Process recordings one at a time
    for index, row in df.iterrows():

        audio_path = Path(row["audio_path"])

        transcript = row["transcript"]

        try:

            # Extract normalized Log-Mel features
            features = extract_features(audio_path)

            # Check feature dimensions
            if features.ndim != 2 or features.shape[1] != 80:
                raise ValueError(
                    f"Unexpected feature shape: {features.shape}"
                )

            # Check numerical values
            if not np.isfinite(features).all():
                raise ValueError(
                    "Features contain NaN or infinite values."
                )

            # Create a unique feature filename
            feature_filename = (
                f"{index:06d}_{audio_path.stem}.npy"
            )

            feature_path = (
                split_feature_dir / feature_filename
            )

            # Save features as a NumPy file
            np.save(feature_path, features)

            # Store information for the new CSV
            processed_records.append({

                "audio_path": str(audio_path.resolve()),

                "feature_path": str(feature_path.resolve()),

                "transcript": transcript,

                "duration_seconds": row["duration_seconds"],

                "num_frames": features.shape[0],

                "feature_dim": features.shape[1]

            })

        except Exception as error:

            failed_records += 1

            print(
                f"ERROR at recording {index}: {error}"
            )

        # Display progress
        if (index + 1) % 100 == 0 or index + 1 == total_records:

            print(
                f"Progress: {index + 1}/{total_records}"
            )

    # Save new feature manifest
    output_csv = (
        PROCESSED_DIR / f"{split_name}_features.csv"
    )

    output_df = pd.DataFrame(processed_records)

    output_df.to_csv(
        output_csv,
        index=False
    )

    # Display summary
    print("\nSplit summary:")
    print("Original recordings:", total_records)
    print("Successfully processed:", len(processed_records))
    print("Failed recordings:", failed_records)

    print("Feature directory:", split_feature_dir)
    print("New CSV:", output_csv)


# ==========================================
# 3. Process available dataset splits
# ==========================================

for split in SPLITS:

    process_split(split)


# ==========================================
# 4. Finish
# ==========================================

print("\n" + "=" * 55)
print("AUDIO PREPROCESSING FINISHED")
print("=" * 55)
