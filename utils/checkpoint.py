from pathlib import Path

import torch


def save_checkpoint(path, model, metadata):
    """Save model state dict and metadata to a checkpoint file."""
    checkpoint = {
        "state_dict": model.state_dict(),
        **metadata,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(path, map_location="cpu"):
    """Load a checkpoint dictionary from disk."""
    return torch.load(Path(path), map_location=map_location)

