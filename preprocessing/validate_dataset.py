
from pathlib import Path
import pandas as pd
import soundfile as sf

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "processed"

CSV_FILES = [
    "train.csv",
    "validation.csv",
    "test.csv"
]


def validate_csv(filename):

    csv_path = DATASET_DIR / filename

    print("\n" + "=" * 55)
    print("Checking:", filename)
    print("=" * 55)

    # Check whether CSV exists
    if not csv_path.exists():
        print("ERROR: CSV file does not exist.")
        return

    # Load CSV
    df = pd.read_csv(csv_path)

    # Check required columns
    required_columns = {
        "audio_path",
        "transcript",
        "duration_seconds"
    }

    if not required_columns.issubset(df.columns):
        print("ERROR: Required columns are missing.")
        print("Found columns:", list(df.columns))
        return

    print("Total recordings:", len(df))

    # Check empty transcripts
    empty_transcripts = df["transcript"].isna().sum()

    print("Empty transcripts:", empty_transcripts)

    # Check invalid durations
    invalid_durations = (
        df["duration_seconds"].isna()
        | (df["duration_seconds"] <= 0)
    ).sum()

    print("Invalid durations:", invalid_durations)

    # Check audio paths
    missing_files = 0
    valid_files = []

    for audio_path in df["audio_path"]:

        path = Path(str(audio_path))

        if path.is_file():
            valid_files.append(path)
        else:
            missing_files += 1

    print("Valid audio paths:", len(valid_files))
    print("Missing audio files:", missing_files)

    # Calculate total duration
    total_seconds = df["duration_seconds"].sum()

    print(
        "Total audio hours:",
        round(total_seconds / 3600, 2)
    )

    # Test whether sample audio can actually be opened
    print("\nTesting first 5 audio recordings:")

    for path in valid_files[:5]:

        try:
            info = sf.info(str(path))

            print(
                "OK:",
                path.name,
                "| Sample rate:",
                info.samplerate,
                "| Channels:",
                info.channels
            )

        except Exception as error:
            print("AUDIO ERROR:", path.name, error)

    # Display sample CSV rows
    print("\nFirst 3 dataset records:")

    print(
        df[
            ["audio_path", "transcript", "duration_seconds"]
        ].head(3).to_string(index=False)
    )


# Validate available CSV files
for filename in CSV_FILES:
    validate_csv(filename)

print("\nDATASET VALIDATION FINISHED.")
