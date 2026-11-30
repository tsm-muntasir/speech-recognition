
import torch

from models.lstm_model import SpeechRecognitionLSTM
from training.data_loader import create_dataloader


# Load one batch of real audio features
train_loader = create_dataloader("train")
batch = next(iter(train_loader))

features = batch["features"]
input_lengths = batch["input_lengths"]

# Create the model
model = SpeechRecognitionLSTM(
    input_size=80,
    hidden_size=128,
    num_layers=1,
    num_classes=29
)

# Evaluation mode for this test
model.eval()

# Forward pass
with torch.no_grad():
    logits, output_lengths = model(
        features,
        input_lengths
    )

print("\n========== MODEL TEST ==========")

print("Input shape:", features.shape)
print("Input lengths:", input_lengths.tolist())

print("Output shape:", logits.shape)
print("Output lengths:", output_lengths.tolist())

print("Model parameters:",
      sum(p.numel() for p in model.parameters()))

print("Output data type:", logits.dtype)

# Verify output dimensions
assert logits.ndim == 3
assert logits.shape[0] == features.shape[0]
assert logits.shape[1] == features.shape[1]
assert logits.shape[2] == 29

assert torch.equal(output_lengths, input_lengths)
assert torch.isfinite(logits).all()

print("\nALL MODEL TESTS PASSED!")
