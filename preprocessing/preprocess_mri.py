"""Pack a normalized prostate ROI into the five Run-2 input channels."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

SPACING_XYZ = (0.75, 0.75, 2.0)
CONTEXT_MM = 7.0
MAX_VOXELS = 12_000_000


def read_triplet(t2w_nyul: Path, adc_registered: Path, gland_mask: Path):
    """Read three co-registered, prostate-ROI NIfTIs in one physical grid."""
    import nibabel as nib

    paths = [Path(t2w_nyul), Path(adc_registered), Path(gland_mask)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    images = [nib.load(str(p)) for p in paths]
    reference = images[0]
    if len(reference.shape) != 3:
        raise ValueError(f"T2W must be a 3D NIfTI, got {reference.shape}")
    for image, path in zip(images[1:], paths[1:]):
        if image.shape != reference.shape or not np.allclose(
            image.affine, reference.affine, atol=1e-4, rtol=0
        ):
            raise ValueError(f"Image not registered to T2W reference grid: {path}")
    affine = reference.affine
    if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise ValueError("Invalid T2W affine")
    arrays = [np.asarray(img.dataobj, dtype=np.float32) for img in images]
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Nonfinite MRI intensity values")
    if not (arrays[2] > 0.5).any():
        raise ValueError("Empty prostate mask")
    return arrays, affine


def physical_output_geometry(shape_xyz, affine, spacing_xyz):

    corners = np.array(
        list(itertools.product(*[(-0.5, n - 0.5) for n in shape_xyz])), dtype=np.float64
    )
    world = (affine[:3, :3] @ corners.T).T + affine[:3, 3]
    origin = world.min(axis=0)
    size = np.ceil((world.max(axis=0) - origin) / np.array(spacing_xyz)).astype(int)
    if np.any(size < 1):
        raise ValueError("Invalid physical output geometry")
    return origin, size


def gpu_resample(arrays, affine, spacing, device, max_voxels):
    """Resample T2W/ADC (trilinear) and gland (nearest) on the Run-2 RAS grid."""
    out_origin, nxyz = physical_output_geometry(arrays[0].shape, affine, spacing)
    nx, ny, nz = map(int, nxyz)
    if nx * ny * nz > max_voxels:
        raise ValueError(
            f"MRI ROI needs {nx*ny*nz:,} voxels; exceeds {max_voxels:,}. "
            "Provide the training-compatible gland-centered ROI, not full pelvic MRI."
        )
    sp = torch.tensor(spacing, device=device, dtype=torch.float32)
    org = torch.tensor(out_origin, device=device, dtype=torch.float32)
    iz, iy, ix = torch.meshgrid(
        torch.arange(nz, device=device),
        torch.arange(ny, device=device),
        torch.arange(nx, device=device),
        indexing="ij",
    )
    ras = torch.stack(
        [
            org[0] + (ix + 0.5) * sp[0],
            org[1] + (iy + 0.5) * sp[1],
            org[2] + (iz + 0.5) * sp[2],
        ],
        dim=-1,
    )
    inv = torch.as_tensor(np.linalg.inv(affine), device=device, dtype=torch.float32)
    xyz = ras @ inv[:3, :3].T + inv[:3, 3]
    nx0, ny0, nz0 = arrays[0].shape
    grid = torch.stack(
        [
            2 * xyz[..., 0] / max(nx0 - 1, 1) - 1,
            2 * xyz[..., 1] / max(ny0 - 1, 1) - 1,
            2 * xyz[..., 2] / max(nz0 - 1, 1) - 1,
        ],
        dim=-1,
    ).unsqueeze(0)

    def source(values):
        values = np.ascontiguousarray(np.transpose(values, (2, 1, 0)))
        return torch.from_numpy(values).to(device)[None, None]

    mri = torch.cat([source(arrays[0]), source(arrays[1])], dim=1)
    masks = source((arrays[2] > 0.5).astype(np.float32))
    with torch.no_grad():
        new_mri = F.grid_sample(
            mri, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        new_masks = F.grid_sample(
            masks, grid, mode="nearest", padding_mode="zeros", align_corners=True
        )
    return new_mri, new_masks, (nx, ny, nz)


def pack_nifti(
    t2w_nyul: Path,
    adc_registered: Path,
    gland_mask: Path,
    device: torch.device,
    max_voxels: int = MAX_VOXELS,
) -> torch.Tensor:
    """Return original five-channel [T2W, ADC, gland, context, prior] tensor.

    T2W Nyul matching and gland-centered source ROI cropping must be completed
    before this function. Tumor masks and clinical outcomes are not inputs.
    """
    arrays, affine = read_triplet(t2w_nyul, adc_registered, gland_mask)
    mri, masks, _ = gpu_resample(arrays, affine, SPACING_XYZ, device, max_voxels)
    gland = (masks[:, 0:1] > 0.5).float()
    if not gland.any():
        raise ValueError("Gland missing after physical resampling")

    values = mri[:, 1:2][gland.bool()]
    bounds = torch.quantile(values, torch.tensor([0.005, 0.995], device=device))
    adc = mri[:, 1:2].clamp(bounds[0], bounds[1])
    gland_values = adc[gland.bool()]
    sd = gland_values.std(unbiased=False)
    if sd < 1e-6:
        raise ValueError("ADC has near-zero within-gland variance")
    adc = (adc - gland_values.mean()) / sd.clamp_min(1e-6)

    sx, sy, sz = SPACING_XYZ
    rz, ry, rx = (
        math.ceil(CONTEXT_MM / sz),
        math.ceil(CONTEXT_MM / sy),
        math.ceil(CONTEXT_MM / sx),
    )
    dilated = F.max_pool3d(gland, (2 * rz + 1, 1, 1), stride=1, padding=(rz, 0, 0))
    dilated = F.max_pool3d(dilated, (1, 2 * ry + 1, 1), stride=1, padding=(0, ry, 0))
    dilated = F.max_pool3d(dilated, (1, 1, 2 * rx + 1), stride=1, padding=(0, 0, rx))
    context = (dilated > 0.5).float()
    prior = 0.50 * context + 0.50 * gland
    depth, height, width = map(int, gland.shape[-3:])
    pad = (0, (-width) % 16, 0, (-height) % 16, 0, (-depth) % 8)
    stacked = torch.cat([mri[:, 0:1], adc, gland, context, prior], dim=1)
    stacked = F.pad(stacked, pad, mode="constant", value=0)
    return stacked[0].float().contiguous()


def read_packed(path: Path) -> torch.Tensor:
    """Read an existing, trusted Run-2 five-channel .pt cache."""
    item = torch.load(Path(path), map_location="cpu", weights_only=True)
    packed = item["x"] if isinstance(item, dict) else item
    if not isinstance(packed, torch.Tensor):
        raise ValueError("Packed input contains no tensor")
    return packed.float()


def normalize_packed(packed: torch.Tensor, shift: float, scale: float) -> torch.Tensor:
    """Original Run-2 input normalization, performed immediately before inference."""
    if packed.ndim != 4 or packed.shape[0] != 5:
        raise ValueError("Expected packed MRI tensor of shape [5, D, H, W]")
    if not torch.isfinite(packed).all():
        raise ValueError("Packed MRI contains invalid values")
    if (
        min(packed.shape[1:]) <= 0
        or packed.shape[1] % 8
        or any(d % 16 for d in packed.shape[2:])
    ):
        raise ValueError("Packed MRI dimensions must be multiples of D=8, H/W=16")
    if scale <= 0:
        raise ValueError("Invalid saved T2 normalization scale")
    gland = packed[2] > 0.5
    context = packed[3] > 0.5
    if not gland.any() or (gland & ~context).any():
        raise ValueError("Missing gland or context fails to cover gland")
    if ((packed[4] > 1e-6) & ~context).any():
        raise ValueError("Attention prior extends beyond gland context")
    x = packed.clone().unsqueeze(0)
    x[:, 0:1] = (x[:, 0:1] - float(shift)) / float(scale)
    x[:, 0:2] = x[:, 0:2].clamp(-6, 6)
    x[:, 0:2] *= x[:, 3:4]
    return x
