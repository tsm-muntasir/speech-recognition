
from pathlib import Path
import pandas as pd

from preprocessing.text_encoder import (
    load_vocabulary,
    encode_text,
    decode_tokens
)
from preprocessing.text_encoder import (
    load_vocabulary,
    encode_text,
    decode_text,
    decode_tokens
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_CSV = PROJECT_DIR / "dataset" / "processed" / "train.csv"


# ==========================================
# 2. LOAD VOCABULARY
# ==========================================

char_to_idx, idx_to_char, blank_index = load_vocabulary()

print("Vocabulary loaded successfully.")
print("Vocabulary size:", len(char_to_idx))
print("Blank index:", blank_index)


# ==========================================
# 3. LOAD REAL TRAINING TRANSCRIPT
# ==========================================

if not TRAIN_CSV.exists():
    raise FileNotFoundError(
        f"Training CSV not found: {TRAIN_CSV}"
    )

df = pd.read_csv(TRAIN_CSV)

if df.empty:
    raise ValueError("Training CSV is empty.")

original_transcript = str(df.iloc[0]["transcript"])

print("\nOriginal transcript:")
print(original_transcript)


# ==========================================
# 4. TEST TEXT ENCODING
# ==========================================

encoded = encode_text(
    original_transcript,
    char_to_idx
)

print("\nEncoded transcript:")
print(encoded)

print("\nNumber of characters:", len(original_transcript))
print("Number of token IDs:", len(encoded))

if len(original_transcript) != len(encoded):
    raise AssertionError(
        "Character count and token count do not match!"
    )

print("\nText encoding test PASSED.")


# ==========================================
# 5. TEST NORMAL TEXT DECODING
# ==========================================

decoded = decode_text(
    encoded,
    idx_to_char
)

print("\nDecoded transcript:")
print(decoded)

if decoded == original_transcript:
    print("\nNormal encoding/decoding test PASSED.")
else:
    raise AssertionError(
        "Normal encoding/decoding test failed!"
    )


# ==========================================
# 6. TEST CTC REPEATED CHARACTERS
# ==========================================

test_text = "EFFORTS"

test_encoded = encode_text(
    test_text,
    char_to_idx
)

# Insert a blank between every character.
ctc_predictions = []

for token in test_encoded:
    ctc_predictions.append(token)
    ctc_predictions.append(blank_index)

print("\nCTC test text:")
print(test_text)

print("\nSimulated CTC predictions:")
print(ctc_predictions)

ctc_decoded = decode_tokens(
    ctc_predictions,
    idx_to_char,
    blank_index=blank_index
)

print("\nCTC decoded text:")
print(ctc_decoded)

if ctc_decoded == test_text:
    print("\nCTC repeated-character test PASSED.")
else:
    raise AssertionError(
        "CTC repeated-character test failed!"
    )


# ==========================================
# 7. TEST CONSECUTIVE DUPLICATE COLLAPSING
# ==========================================

first_token = test_encoded[0]

duplicate_predictions = [
    first_token,
    first_token,
    blank_index
]

duplicate_decoded = decode_tokens(
    duplicate_predictions,
    idx_to_char,
    blank_index=blank_index
)

expected = idx_to_char[first_token]

print("\nDuplicate collapsing test:")
print("Predictions:", duplicate_predictions)
print("Decoded:", duplicate_decoded)
print("Expected:", expected)

if duplicate_decoded == expected:
    print("\nDuplicate collapsing test PASSED.")
else:
    raise AssertionError(
        "Duplicate collapsing test failed!"
    )


# ==========================================
# 8. FINAL RESULT
# ==========================================

print("\n======================================")
print("ALL TEXT ENCODING TESTS PASSED!")
print("======================================")
