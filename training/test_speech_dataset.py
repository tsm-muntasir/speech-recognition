
import torch

from training.speech_dataset import SpeechDataset


# ==========================================
# 1. LOAD TRAINING DATASET
# ==========================================

dataset = SpeechDataset(split="train")


# ==========================================
# 2. CHECK DATASET SIZE
# ==========================================

print("\n========== DATASET INFORMATION ==========")

print("Total training recordings:", len(dataset))


# ==========================================
# 3. LOAD FIRST TRAINING EXAMPLE
# ==========================================

sample = dataset[0]

features = sample["features"]
targets = sample["targets"]

input_length = sample["input_length"]
target_length = sample["target_length"]

transcript = sample["transcript"]


# ==========================================
# 4. DISPLAY INFORMATION
# ==========================================

print("\n========== FIRST TRAINING SAMPLE ==========")

print("Transcript:")
print(transcript)

print("\nEncoded target:")
print(targets.tolist())

print("\nFeature shape:")
print(features.shape)

print("\nTarget shape:")
print(targets.shape)

print("\nInput length:", input_length)
print("Target length:", target_length)

print("\nFeature data type:", features.dtype)
print("Target data type:", targets.dtype)


# ==========================================
# 5. VALIDATE DATA
# ==========================================

assert isinstance(features, torch.Tensor)

assert isinstance(targets, torch.Tensor)

assert features.ndim == 2

assert features.shape[1] == 80

assert targets.ndim == 1

assert features.dtype == torch.float32

assert targets.dtype == torch.long

assert input_length == features.shape[0]

assert target_length == targets.shape[0]

assert torch.isfinite(features).all()

assert torch.all(targets > 0)


# ==========================================
# 6. FINAL RESULT
# ==========================================

print("\n==========================================")
print("FIRST TRAINING SAMPLE LOADED SUCCESSFULLY")
print("ALL DATASET TESTS PASSED!")
print("==========================================")
