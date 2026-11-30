
from pathlib import Path
import csv
import random
import soundfile as sf

# ----------------------------------
# 1. Project configuration
# ----------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_DIR / "dataset" / "raw"
OUTPUT_DIR = PROJECT_DIR / "dataset" / "processed"

# Maximum training audio duration
MAX_TRAIN_HOURS = 2

# Reproducible random selection of chapters
RANDOM_SEED = 42


# ----------------------------------
# 2. Find the LibriSpeech directory
# ----------------------------------

candidates = [
    RAW_DIR / "LibriSpeech",
    RAW_DIR
]

LIBRISPEECH_DIR = None

for candidate in candidates:
    if (candidate / "train-clean-100").is_dir():
        LIBRISPEECH_DIR = candidate
        break

if LIBRISPEECH_DIR is None:
    raise FileNotFoundError(
        "Could not find train-clean-100. "
        "Check your LibriSpeech extraction location."
    )


# ----------------------------------
# 3. Read audio and transcript pairs
# ----------------------------------

def read_subset(subset_name, max_hours=None):

    subset_dir = LIBRISPEECH_DIR / subset_name

    if not subset_dir.is_dir():
        print(f"WARNING: {subset_name} was not found.")
        return []

    transcript_files = list(
        subset_dir.rglob("*.trans.txt")
    )

    # Randomize chapter order for training selection
    random_generator = random.Random(RANDOM_SEED)
    random_generator.shuffle(transcript_files)

    records = []
    total_seconds = 0
    max_seconds = (
        max_hours * 3600
        if max_hours is not None
        else None
    )

    missing_audio = 0

    for transcript_file in transcript_files:

        chapter_dir = transcript_file.parent

        with transcript_file.open(
            "r", encoding="utf-8"
        ) as file:

            for line in file:

                line = line.strip()

                if not line:
                    continue

                # Separate recording ID and transcript
                parts = line.split(" ", 1)

                if len(parts) != 2:
                    continue

                recording_id, transcript = parts

                audio_file = (
                    chapter_dir / f"{recording_id}.flac"
                )

                if not audio_file.is_file():
                    missing_audio += 1
                    continue

                # Read audio metadata without loading all audio
                audio_info = sf.info(str(audio_file))

                duration = (
                    audio_info.frames / audio_info.samplerate
                )

                # Stop when the requested duration is reached
                if (
                    max_seconds is not None
                    and total_seconds >= max_seconds
                ):
                    break

                records.append({
                    "audio_path": str(audio_file.resolve()),
                    "transcript": transcript,
                    "duration_seconds": round(duration, 3)
                })

                total_seconds += duration

        if (
            max_seconds is not None
            and total_seconds >= max_seconds
        ):
            break

    print(f"\nSubset: {subset_name}")
    print(f"Audio recordings: {len(records)}")
    print(f"Total hours: {total_seconds / 3600:.2f}")
    print(f"Missing audio files: {missing_audio}")

    return records


# ----------------------------------
# 4. Save records as a CSV file
# ----------------------------------

def save_csv(records, filename):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / filename

    columns = [
        "audio_path",
        "transcript",
        "duration_seconds"
    ]

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(records)

    print(f"CSV saved: {output_file}")


# ----------------------------------
# 5. Prepare training dataset
# ----------------------------------

train_records = read_subset(
    "train-clean-100",
    max_hours=MAX_TRAIN_HOURS
)

if not train_records:
    raise RuntimeError("No training recordings were found.")

save_csv(train_records, "train.csv")


# ----------------------------------
# 6. Prepare validation dataset
# ----------------------------------

validation_records = read_subset("dev-clean")

if validation_records:
    save_csv(validation_records, "validation.csv")


# ----------------------------------
# 7. Prepare test dataset
# ----------------------------------

test_records = read_subset("test-clean")

if test_records:
    save_csv(test_records, "test.csv")


# ----------------------------------
# 8. Final summary
# ----------------------------------

print("\n========== DATASET PREPARATION COMPLETE ==========")

print("Training examples:", len(train_records))
print("Validation examples:", len(validation_records))
print("Test examples:", len(test_records))

print("\nOutput directory:", OUTPUT_DIR)
