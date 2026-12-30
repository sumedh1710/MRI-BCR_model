"""Align ADC, normalize T2W and crop the three images on a shared grid."""

import numpy as np
import SimpleITK as sitk
from preprocessing.registration import register
from preprocessing.normalization import normalize
from preprocessing.quality_control import save_qc
from preprocessing.sequence_selector import write_nifti


def prepare(t2_path, adc_path, gland_path, folder, reference, aligned):
    t2, adc, mask = [
        sitk.ReadImage(str(p), sitk.sitkFloat32)
        for p in (t2_path, adc_path, gland_path)
    ]
    if any(
        im.GetDimension() != 3
        or im.GetNumberOfComponentsPerPixel() != 1
        or not np.isfinite(sitk.GetArrayViewFromImage(im)).all()
        for im in (t2, adc, mask)
    ):
        raise ValueError("Expected finite scalar 3D images")
    if not mask.IsSameImageGeometryAs(t2, 1e-4, 1e-4):
        raise ValueError("Gland mask must be on the T2W grid")
    mask = mask > 0.5
    if aligned:
        adc = sitk.Resample(
            adc, t2, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32
        )
    else:
        adc = register(t2, adc)
    normalized = normalize(t2, mask, reference)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(mask)
    bounds = stats.GetBoundingBox(1)
    spacing = np.array(t2.GetSpacing())
    margin = (np.ceil(3 / spacing) + np.ceil(4 / spacing)).astype(int)
    start = np.array(bounds[:3]) - margin
    size = np.array(bounds[3:]) + 2 * margin
    lower = np.maximum(0, -start)
    upper = np.maximum(0, start + size - t2.GetSize())
    box = np.zeros(t2.GetSize()[::-1], dtype=np.uint8)
    box[
        tuple(slice(max(0, a), b) for a, b in zip(start[::-1], (start + size)[::-1]))
    ] = 1
    boundary = sitk.GetImageFromArray(box)
    boundary.CopyInformation(t2)
    box_path = write_nifti(boundary, folder / "box.nii.gz")
    mask_path = write_nifti(mask, folder / "mask.nii.gz")
    adc_full = write_nifti(adc, folder / "aligned.nii.gz")
    for path, name in [(t2_path, "t2"), (adc_full, "adc")]:
        save_qc(path, mask_path, box_path, folder, name)
    paths = []
    for im, name in zip((normalized, adc, mask), ("t2_nyul", "adc_roi", "gland_roi")):
        padded = sitk.ConstantPad(im, lower.tolist(), upper.tolist(), 0)
        crop = sitk.RegionOfInterest(padded, size.tolist(), (start + lower).tolist())
        paths.append(write_nifti(crop, folder / (name + ".nii.gz")))
    return paths
