
import torch
from pathlib import Path

from models.lstm_model import SpeechRecognitionLSTM
from training.data_loader import create_dataloader
from training.ctc_loss import SpeechCTCLoss

from training.config import (
    INPUT_SIZE,
    HIDDEN_SIZE,
    NUM_LAYERS,
    NUM_CLASSES,
    LEARNING_RATE,
    NUM_EPOCHS,
    GRADIENT_CLIP,
    DEVICE,
    BLANK_INDEX
)


PROJECT_DIR = Path(__file__).resolve().parent.parent

CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device
):

    model.train()

    total_loss = 0.0
    total_batches = 0

    for batch_index, batch in enumerate(train_loader):

        features = batch["features"].to(device)
        targets = batch["targets"].to(device)

        input_lengths = batch["input_lengths"].to(device)
        target_lengths = batch["target_lengths"].to(device)

        # Clear previous gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward propagation
        logits, output_lengths = model(
            features,
            input_lengths
        )

        # Calculate CTC loss
        loss = criterion(
            logits,
            targets,
            output_lengths,
            target_lengths
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Invalid training loss at batch {batch_index}"
            )

        # Backpropagation
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP
        )

        # Update model parameters
        optimizer.step()

        total_loss += loss.item()
        total_batches += 1

        if (batch_index + 1) % 10 == 0:
            print(
                f"Batch {batch_index + 1}/{len(train_loader)} "
                f"| Loss: {loss.item():.4f}"
            )

    return total_loss / max(total_batches, 1)


def validate_one_epoch(
    model,
    validation_loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0
    total_batches = 0

    with torch.no_grad():

        for batch in validation_loader:

            features = batch["features"].to(device)
            targets = batch["targets"].to(device)

            input_lengths = batch["input_lengths"].to(device)
            target_lengths = batch["target_lengths"].to(device)

            logits, output_lengths = model(
                features,
                input_lengths
            )

            loss = criterion(
                logits,
                targets,
                output_lengths,
                target_lengths
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Invalid validation loss detected."
                )

            total_loss += loss.item()
            total_batches += 1

    return total_loss / max(total_batches, 1)


def main():

    device = torch.device(DEVICE)

    print("Training device:", device)

    # Load datasets
    train_loader = create_dataloader("train")
    validation_loader = create_dataloader("validation")

    print("Training recordings:", len(train_loader.dataset))
    print("Validation recordings:", len(validation_loader.dataset))

    # Create model
    model = SpeechRecognitionLSTM(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES
    ).to(device)

    # Create CTC loss
    criterion = SpeechCTCLoss(
        blank_index=BLANK_INDEX
    )

    # Create optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_validation_loss = float("inf")

    print("\nStarting training...\n")

    for epoch in range(NUM_EPOCHS):

        print(
            f"\n========== EPOCH {epoch + 1}/{NUM_EPOCHS} =========="
        )

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        validation_loss = validate_one_epoch(
            model,
            validation_loader,
            criterion,
            device
        )

        print("\nEpoch results:")
        print(f"Training loss:   {train_loss:.4f}")
        print(f"Validation loss: {validation_loss:.4f}")

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "validation_loss": validation_loss
        }

        # Save latest checkpoint
        torch.save(
            checkpoint,
            CHECKPOINT_DIR / "latest_checkpoint.pth"
        )

        # Save best model
        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            torch.save(
                checkpoint,
                CHECKPOINT_DIR / "best_model.pth"
            )

            print("New best model saved!")

    print("\nTraining completed.")
    print("Best validation loss:", best_validation_loss)


if __name__ == "__main__":
    main()
