
import numpy as np

def normalize_mfcc(mfcc):
    """
    mfcc shape: (time_steps, features)
    """

    mean = np.mean(mfcc, axis=0)
    std = np.std(mfcc, axis=0)

    # Avoid division by zero
    std = np.maximum(std, 1e-8)

    normalized = (mfcc - mean) / std

    return normalized
