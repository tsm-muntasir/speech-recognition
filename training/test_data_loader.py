
import torch

from training.data_loader import create_dataloader


# ==========================================
# 1. CREATE TRAINING DATALOADER
# ==========================================

train_loader = create_dataloader("train")


print("\n========== DATALOADER INFORMATION ==========")

print("Number of batches:", len(train_loader))


# ==========================================
# 2. LOAD FIRST BATCH
# ==========================================

batch = next(iter(train_loader))


# ==========================================
# 3. EXTRACT BATCH DATA
# ==========================================

features = batch["features"]

targets = batch["targets"]

input_lengths = batch["input_lengths"]

target_lengths = batch["target_lengths"]

transcripts = batch["transcripts"]


# ==========================================
# 4. DISPLAY SHAPES
# ==========================================

print("\n========== FIRST BATCH ==========")

print("Features shape:", features.shape)

print("Targets shape:", targets.shape)

print("Input lengths:", input_lengths.tolist())

print("Target lengths:", target_lengths.tolist())

print("Number of transcripts:", len(transcripts))


# ==========================================
# 5. VALIDATE BATCH
# ==========================================

assert features.ndim == 3

assert features.shape[0] <= 4

assert features.shape[2] == 80

assert targets.ndim == 1

assert input_lengths.ndim == 1

assert target_lengths.ndim == 1

assert len(input_lengths) == features.shape[0]

assert len(target_lengths) == features.shape[0]

assert len(transcripts) == features.shape[0]

assert targets.numel() == target_lengths.sum().item()

assert torch.all(input_lengths > 0)

assert torch.all(target_lengths > 0)

assert torch.all(
    input_lengths <= features.shape[1]
)

assert torch.isfinite(features).all()

assert features.dtype == torch.float32

assert targets.dtype == torch.long

assert input_lengths.dtype == torch.long

assert target_lengths.dtype == torch.long


# ==========================================
# 6. DISPLAY TRANSCRIPTS
# ==========================================

print("\n========== TRANSCRIPTS ==========")

for index, transcript in enumerate(transcripts):

    print(f"\nRecording {index + 1}:")
    print(transcript)

    print("Input length:", input_lengths[index].item())

    print("Target length:", target_lengths[index].item())


# ==========================================
# 7. FINAL RESULT
# ==========================================

print("\n==========================================")
print("DATALOADER TEST COMPLETED SUCCESSFULLY!")
print("==========================================")
