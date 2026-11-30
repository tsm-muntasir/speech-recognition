
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpeechCTCLoss:

    def __init__(self, blank_index=0):
        self.blank_index = blank_index

        self.criterion = nn.CTCLoss(
            blank=blank_index,
            reduction="mean",
            zero_infinity=True
        )

    def __call__(
        self,
        logits,
        targets,
        input_lengths,
        target_lengths
    ):

        # Convert raw logits to log probabilities
        log_probs = F.log_softmax(
            logits,
            dim=2
        )

        # CTC expects [Time, Batch, Classes]
        log_probs = log_probs.transpose(0, 1)

        # Calculate CTC loss
        loss = self.criterion(
            log_probs,
            targets,
            input_lengths,
            target_lengths
        )

        return loss
