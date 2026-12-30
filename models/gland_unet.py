"""Load the three-channel MONAI gland segmentation network."""

from pathlib import Path
import torch
from monai.networks.nets import UNet


def build_gland_model(checkpoint: Path, device):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Gland checkpoint not found: {checkpoint}")

    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=3,
        channels=(16, 32, 64, 128, 256, 512),
        strides=(2, 2, 2, 2, 2),
        num_res_units=4,
        norm="BATCH",
        act="PRELU",
        dropout=0.15,
    ).to(device)

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    state = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state.items()
    }

    model.load_state_dict(state, strict=True)
    return model.eval()
