"""Overlay the gland and crop boundary on axial MRI slices."""

from pathlib import Path
import numpy as np
import SimpleITK as sitk
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def norm01(array):
    low, high = np.percentile(array, [1, 99])
    if high <= low:
        return np.zeros_like(array, dtype=np.float32)
    return np.clip((array - low) / (high - low), 0, 1)


def pick_mask_slices(mask, count=12):
    indices = np.where(mask.sum(axis=(1, 2)) > 0)[0]

    if len(indices) <= count:
        return indices

    positions = np.linspace(0, len(indices) - 1, count, dtype=int)
    return indices[positions]


def save_qc(
    t2_path: Path, gland_path: Path, box_path: Path, output_dir: Path, case_id: str
):
    output_dir.mkdir(parents=True, exist_ok=True)

    t2 = sitk.GetArrayFromImage(sitk.ReadImage(str(t2_path)))
    gland = sitk.GetArrayFromImage(sitk.ReadImage(str(gland_path))) > 0
    box = sitk.GetArrayFromImage(sitk.ReadImage(str(box_path))) > 0

    slice_ids = pick_mask_slices(gland, 12)

    if len(slice_ids) == 0:
        raise RuntimeError("Cannot create QC image because gland mask is empty.")

    montage_path = output_dir / f"{case_id}_gland_qc.png"

    cols = 4
    rows = int(np.ceil(len(slice_ids) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), dpi=160)
    axes = np.atleast_1d(axes).ravel()

    for ax in axes[len(slice_ids) :]:
        ax.axis("off")

    for index, z in enumerate(slice_ids):
        ax = axes[index]
        ax.imshow(norm01(t2[z]), cmap="gray", origin="lower")
        ax.contour(
            gland[z].astype(float),
            levels=[0.5],
            colors="red",
            linewidths=1.8,
            origin="lower",
        )
        if box[z].any():
            ax.contour(
                box[z].astype(float),
                levels=[0.5],
                colors="yellow",
                linewidths=1.2,
                origin="lower",
            )
        ax.set_title(f"{case_id} | z={z}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(montage_path, bbox_inches="tight")
    plt.close(fig)

    return montage_path
