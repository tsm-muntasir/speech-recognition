
import torch

from models.lstm_model import SpeechRecognitionLSTM
from training.data_loader import create_dataloader
from training.ctc_loss import SpeechCTCLoss


# CPU configuration
device = torch.device("cpu")

# Load one real training batch
train_loader = create_dataloader("train")
batch = next(iter(train_loader))

features = batch["features"].to(device)
targets = batch["targets"].to(device)

input_lengths = batch["input_lengths"].to(device)
target_lengths = batch["target_lengths"].to(device)


# Create model
model = SpeechRecognitionLSTM(
    input_size=80,
    hidden_size=128,
    num_layers=1,
    num_classes=29
).to(device)


# Create CTC loss
criterion = SpeechCTCLoss(blank_index=0)


# Create optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# Save initial weights
initial_weights = (
    model.fc.weight.detach().clone()
)


print("\n========== TRAINING STEP TEST ==========")

# Enable training mode
model.train()

# Clear gradients
optimizer.zero_grad(set_to_none=True)

# Forward propagation
logits, output_lengths = model(
    features,
    input_lengths
)

print("Input shape:", features.shape)
print("Output shape:", logits.shape)

# Calculate loss
loss = criterion(
    logits,
    targets,
    output_lengths,
    target_lengths
)

print("CTC Loss:", loss.item())

assert torch.isfinite(loss)

# Backpropagation
loss.backward()

# Check gradients
gradient_exists = False

for name, parameter in model.named_parameters():

    if parameter.grad is not None:

        gradient_exists = True

        print(
            f"{name}: gradient norm = "
            f"{parameter.grad.norm().item():.6f}"
        )

assert gradient_exists, "No gradients were calculated!"

# Clip gradients
torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=5.0
)

# Update weights
optimizer.step()

# Compare weights
updated_weights = model.fc.weight.detach()

weights_changed = not torch.equal(
    initial_weights,
    updated_weights
)

print("\nWeights changed:", weights_changed)

assert weights_changed, "Model weights did not change!"

print("\n========================================")
print("BACKPROPAGATION TEST PASSED!")
print("MODEL WEIGHTS UPDATED SUCCESSFULLY!")
print("========================================")
