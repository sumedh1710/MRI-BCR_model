"""Segment the gland on T2W and map the mask back to its original grid."""

from pathlib import Path
import numpy as np
import SimpleITK as sitk
import torch
from scipy import ndimage
from monai.inferers import sliding_window_inference
from preprocessing.sequence_selector import write_nifti
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    ScaleIntensityd,
    Spacingd,
)

GLAND_SPACING = (0.5, 0.5, 0.5)
GLAND_ROI_SIZE = (96, 96, 96)
GLAND_SW_BATCH_SIZE = 4
GLAND_OVERLAP = 0.5


def resample_spacing(image, new_spacing, interpolator=sitk.sitkBSpline):
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()

    new_size = [
        int(round(original_size[i] * original_spacing[i] / new_spacing[i]))
        for i in range(3)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetInterpolator(interpolator)
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetDefaultPixelValue(0)

    return resampler.Execute(image)


def pad_image(image, minimum_size=GLAND_ROI_SIZE):
    size = image.GetSize()
    lower = [max((minimum_size[i] - size[i]) // 2, 0) for i in range(3)]
    upper = [max(minimum_size[i] - size[i] - lower[i], 0) for i in range(3)]
    return sitk.ConstantPad(image, lower, upper, constant=0)


def prepare_t2_for_gland(t2_path: Path, output_path: Path):
    image = sitk.ReadImage(str(t2_path))
    image = sitk.DICOMOrient(image, "RAS")
    image = resample_spacing(image, GLAND_SPACING, sitk.sitkBSpline)
    image = pad_image(image, GLAND_ROI_SIZE)
    return write_nifti(image, output_path)


GLAND_TRANSFORM = Compose(
    [
        LoadImaged(keys=["image"], reader="NibabelReader"),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS", labels=None),
        Spacingd(keys=["image"], pixdim=GLAND_SPACING, mode=("bilinear",)),
        ScaleIntensityd(keys="image", minv=0, maxv=1),
        NormalizeIntensityd(keys="image"),
        EnsureTyped(keys=["image"]),
    ]
)


def predict_gland_probability(preprocessed_t2_path: Path, model, device):
    sample = GLAND_TRANSFORM({"image": str(preprocessed_t2_path)})
    image = sample["image"]

    if image.ndim == 4:
        image = image.unsqueeze(0)

    image = image.to(device=device, dtype=torch.float32)

    with torch.inference_mode():
        logits = sliding_window_inference(
            image,
            roi_size=GLAND_ROI_SIZE,
            sw_batch_size=GLAND_SW_BATCH_SIZE,
            predictor=model,
            overlap=GLAND_OVERLAP,
        )
        probability = torch.sigmoid(logits[:, 1:2])

    return probability[0, 0].detach().cpu().numpy().astype(np.float32)


def save_array_using_reference(array_xyz, reference_path: Path, output_path: Path):
    reference = sitk.ReadImage(str(reference_path))
    reference_size = reference.GetSize()

    if tuple(array_xyz.shape) == tuple(reference_size):
        array_zyx = np.transpose(array_xyz, (2, 1, 0))
    elif tuple(array_xyz.shape) == tuple(reversed(reference_size)):
        array_zyx = array_xyz
    else:
        raise RuntimeError(
            f"Prediction shape {array_xyz.shape} does not match reference "
            f"size {reference_size}."
        )

    image = sitk.GetImageFromArray(array_zyx)
    image.CopyInformation(reference)
    return write_nifti(image, output_path)


def largest_connected_component(mask):
    labels, count = ndimage.label(mask)

    if count == 0:
        return np.zeros_like(mask, dtype=bool)

    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    label = int(np.argmax(sizes)) + 1
    return labels == label


def clean_gland_probability(probability, threshold):
    mask = probability >= threshold

    if not mask.any():
        raise RuntimeError(f"Gland prediction is empty at threshold {threshold:.3f}.")

    mask = largest_connected_component(mask)
    mask = ndimage.binary_fill_holes(mask)

    structure = ndimage.generate_binary_structure(3, 1)
    mask = ndimage.binary_closing(mask, structure=structure, iterations=2)

    mask = ndimage.binary_fill_holes(mask)
    mask = largest_connected_component(mask)

    if not mask.any():
        raise RuntimeError("Gland prediction became empty after post-processing.")

    return mask.astype(np.uint8)


def resample_mask_to_reference(
    mask_path: Path, reference_path: Path, output_path: Path
):
    mask = sitk.ReadImage(str(mask_path))
    reference = sitk.ReadImage(str(reference_path))

    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0)

    mapped = resampler.Execute(mask)
    mapped = sitk.Cast(mapped > 0, sitk.sitkUInt8)

    return write_nifti(mapped, output_path)


def clean_mask_image(mask_path: Path, output_path: Path):
    image = sitk.ReadImage(str(mask_path))
    array = sitk.GetArrayFromImage(image) > 0

    array = largest_connected_component(array)
    array = ndimage.binary_fill_holes(array).astype(np.uint8)

    if not array.any():
        raise RuntimeError("Mapped gland mask is empty.")

    cleaned = sitk.GetImageFromArray(array)
    cleaned.CopyInformation(image)

    return write_nifti(cleaned, output_path)


def segment(t2, folder, model, device):
    source = prepare_t2_for_gland(t2, folder / "segmentation_input.nii.gz")
    probability = predict_gland_probability(source, model, device)
    mask = clean_gland_probability(probability, 0.5)
    native = save_array_using_reference(
        mask, source, folder / "segmentation_mask.nii.gz"
    )
    mapped = resample_mask_to_reference(native, t2, folder / "gland.nii.gz")
    return clean_mask_image(mapped, mapped)
