
from torch.utils.data import DataLoader

from training.speech_dataset import SpeechDataset
from training.collate import collate_speech_batch


# ==========================================
# 1. CONFIGURATION
# ==========================================

BATCH_SIZE = 4

NUM_WORKERS = 0


# ==========================================
# 2. CREATE DATASET
# ==========================================

def create_dataloader(split="train"):

    dataset = SpeechDataset(split=split)

    # Shuffle training data only.
    shuffle = split == "train"

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        collate_fn=collate_speech_batch,
        pin_memory=False,
        drop_last=False
    )

    return dataloader


# ==========================================
# 3. CREATE ALL DATA LOADERS
# ==========================================

def create_all_dataloaders():

    train_loader = create_dataloader("train")

    validation_loader = create_dataloader("validation")

    test_loader = create_dataloader("test")

    return (
        train_loader,
        validation_loader,
        test_loader
    )
