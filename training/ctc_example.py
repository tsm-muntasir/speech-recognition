
import torch
import torch.nn as nn


# Configuration
batch_size = 2
time_steps = 20
num_classes = 29

# Simulated LSTM output log probabilities
log_probs = torch.randn(
    batch_size,
    time_steps,
    num_classes
)

log_probs = torch.log_softmax(
    log_probs,
    dim=-1
)

# CTC expects (Time, Batch, Classes)
log_probs = log_probs.transpose(0, 1)

# Example encoded targets
# "cat" = [3, 1, 20]
# "hi"  = [8, 9]

targets = torch.tensor(
    [3, 1, 20, 8, 9],
    dtype=torch.long
)

# Actual output lengths
input_lengths = torch.tensor(
    [20, 18],
    dtype=torch.long
)

# Transcript lengths
target_lengths = torch.tensor(
    [3, 2],
    dtype=torch.long
)

# Create CTC loss
criterion = nn.CTCLoss(
    blank=0,
    zero_infinity=True
)

# Calculate loss
loss = criterion(
    log_probs,
    targets,
    input_lengths,
    target_lengths
)

print("Log probability shape:", log_probs.shape)
print("Targets:", targets)
print("CTC Loss:", loss.item())
