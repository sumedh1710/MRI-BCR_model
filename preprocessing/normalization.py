"""Map gland intensities to the frozen pretraining Nyúl reference."""

import json
import numpy as np
import SimpleITK as sitk


def read_reference(path):
    reference = json.loads(path.read_text())
    percentiles = np.array(reference["percentiles"], dtype=float)
    target = np.array(reference["standard_landmarks"], dtype=float)
    if (
        not np.array_equal(percentiles, [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99])
        or target.shape != (11,)
        or not np.isfinite(target).all()
        or np.any(np.diff(target) <= 0)
        or not np.allclose(target[[0, -1]], [0, 1000])
    ):
        raise ValueError(
            "Expected the Run-2 reference with 11 landmarks on the 0 to 1000 scale"
        )
    return percentiles, target


def normalize(t2, mask, reference):
    array = sitk.GetArrayFromImage(t2).astype(np.float32)
    gland = sitk.GetArrayFromImage(mask) > 0
    if gland.sum() < 100 or not np.isfinite(array).all():
        raise ValueError("Invalid T2W image or insufficient gland voxels")
    percentiles, target = reference
    source = np.percentile(array[gland], percentiles)
    keep = np.r_[True, np.diff(source) > 1e-5]
    if keep.sum() < 3:
        raise ValueError("Too few distinct T2W landmarks")
    array[gland] = np.interp(array[gland], source[keep], target[keep])
    result = sitk.GetImageFromArray(array)
    result.CopyInformation(t2)
    return result
