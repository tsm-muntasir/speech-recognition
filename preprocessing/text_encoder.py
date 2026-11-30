
from pathlib import Path
import json


# ==========================================
# 1. VOCABULARY PATH
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

VOCAB_FILE = (
    PROJECT_DIR
    / "dataset"
    / "vocabulary"
    / "vocabulary.json"
)


# ==========================================
# 2. LOAD VOCABULARY
# ==========================================

def load_vocabulary():
    """Load vocabulary and return its mappings."""

    if not VOCAB_FILE.exists():
        raise FileNotFoundError(
            f"Vocabulary file not found: {VOCAB_FILE}"
        )

    with VOCAB_FILE.open("r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    char_to_idx = vocabulary["char_to_idx"]

    idx_to_char = {
        int(index): character
        for index, character in vocabulary["idx_to_char"].items()
    }

    blank_index = int(vocabulary["blank_index"])

    if char_to_idx.get("<BLANK>") != blank_index:
        raise ValueError("Incorrect blank token mapping.")

    return char_to_idx, idx_to_char, blank_index


# ==========================================
# 3. ENCODE TEXT
# ==========================================

def encode_text(text, char_to_idx):
    """Convert text characters into token IDs."""

    encoded = []

    for character in text:
        if character not in char_to_idx:
            raise ValueError(
                f"Unknown character in transcript: {repr(character)}"
            )

        token = char_to_idx[character]

        if token == char_to_idx["<BLANK>"]:
            raise ValueError(
                "Blank token must not appear in target transcripts."
            )

        encoded.append(token)

    return encoded


# ==========================================
# 4. NORMAL TEXT DECODING
# ==========================================

def decode_text(tokens, idx_to_char):
    """Decode token IDs without CTC duplicate collapsing."""

    characters = []

    for token in tokens:
        token = int(token)

        if token not in idx_to_char:
            raise ValueError(f"Unknown token ID: {token}")

        characters.append(idx_to_char[token])

    return "".join(characters)


# ==========================================
# 5. CTC GREEDY DECODING
# ==========================================

def decode_tokens(tokens, idx_to_char, blank_index=0):
    """
    Decode CTC predictions.

    Rules:
    1. Collapse consecutive repeated token IDs.
    2. Remove blank tokens.
    """

    decoded = []

    previous_token = None

    for token in tokens:
        token = int(token)

        if token != previous_token and token != blank_index:
            if token not in idx_to_char:
                raise ValueError(f"Unknown token ID: {token}")

            decoded.append(idx_to_char[token])

        previous_token = token

    return "".join(decoded)
