
import torch

from models.lstm_model import SpeechRecognitionLSTM
from training.data_loader import create_dataloader
from training.ctc_loss import SpeechCTCLoss


# Load real training data
train_loader = create_dataloader("train")
batch = next(iter(train_loader))

features = batch["features"]
targets = batch["targets"]
input_lengths = batch["input_lengths"]
target_lengths = batch["target_lengths"]

# Create model
model = SpeechRecognitionLSTM(
    input_size=80,
    hidden_size=128,
    num_layers=1,
    num_classes=29
)

# Forward pass
model.eval()

with torch.no_grad():
    logits, output_lengths = model(
        features,
        input_lengths
    )

# Create CTC loss
ctc_loss = SpeechCTCLoss(blank_index=0)

# Calculate loss
loss = ctc_loss(
    logits,
    targets,
    output_lengths,
    target_lengths
)

print("\n========== CTC LOSS TEST ==========")

print("Logits shape:", logits.shape)
print("Targets shape:", targets.shape)

print("Input lengths:", output_lengths.tolist())
print("Target lengths:", target_lengths.tolist())

print("CTC loss:", loss.item())

assert torch.isfinite(loss)
assert loss.item() >= 0

print("\nCTC LOSS TEST PASSED!")
