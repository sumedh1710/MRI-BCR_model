"""Identify T2W and ADC from filenames or DICOM series metadata."""

from pathlib import Path
import SimpleITK as sitk

VOLUME_SUFFIXES = (".nii", ".nii.gz", ".mha", ".mhd")


def is_volume(path: Path) -> bool:
    name = path.name.lower()
    return path.is_file() and any(name.endswith(ext) for ext in VOLUME_SUFFIXES)


def dicom_series_in_directory(directory: Path):
    try:
        series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(directory))
    except Exception:
        return []

    if not series_ids:
        return []

    results = []
    for series_id in series_ids:
        try:
            files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
                str(directory), series_id
            )
            if not files:
                continue

            reader = sitk.ImageFileReader()
            reader.SetFileName(files[0])
            reader.LoadPrivateTagsOn()
            reader.ReadImageInformation()

            description = (
                reader.GetMetaData("0008|103e")
                if reader.HasMetaDataKey("0008|103e")
                else ""
            )
            protocol = (
                reader.GetMetaData("0018|1030")
                if reader.HasMetaDataKey("0018|1030")
                else ""
            )

            text = f"{description} {protocol}".strip()
            modality = classify_volume_name(text)

            results.append(
                {
                    "series_id": series_id,
                    "files": files,
                    "description": description,
                    "protocol": protocol,
                    "modality": modality,
                    "directory": directory,
                }
            )
        except Exception:
            continue

    return results


def discover_dicom_series(case_dir: Path):
    all_series = []
    directories = [case_dir]
    directories.extend(p for p in case_dir.rglob("*") if p.is_dir())

    for directory in directories:
        all_series.extend(dicom_series_in_directory(directory))

    return all_series


def write_nifti(image, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path))
    return path


def convert_volume_to_nifti(source: Path, destination: Path):
    image = sitk.ReadImage(str(source))
    if image.GetDimension() != 3:
        raise ValueError(f"Expected 3D image, got {image.GetDimension()}D: {source}")
    return write_nifti(image, destination)


def dicom_to_nifti(series, destination: Path):
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(series["files"])
    image = reader.Execute()

    if image.GetDimension() != 3:
        raise ValueError(f"DICOM series is not 3D: {series['description']}")

    return write_nifti(image, destination)


def classify_volume_name(name):
    text = name.lower()
    if any(
        word in text
        for word in (
            "gland",
            "mask",
            "seg",
            "lesion",
            "tumor",
            "localizer",
            "scout",
            "nyul",
            "probability",
            "bbox",
        )
    ):
        return None
    if "adc" in text or "apparent diffusion coefficient" in text:
        return (
            "adc_reg"
            if any(k in text for k in ("adc_reg", "registered", "adc-reg"))
            else "adc"
        )
    if "t2" in text and not any(
        k in text for k in ("t2*", "t2star", "t2 map", "sag", "coronal", "_cor")
    ):
        return "t2"
    return None


def select(case, folder):
    candidates = []
    masks = []
    for path in sorted(case.rglob("*")):
        if not is_volume(path):
            continue
        name = path.name.lower()
        if name.split(".")[0] in (
            "mask",
            "gland",
            "gland_mask",
            "prostate_mask",
            "generated_gland_mask",
        ):
            masks.append(path)
        kind = classify_volume_name(name)
        if kind:
            candidates.append((kind, name, path))
    if len(masks) > 1:
        raise ValueError("Multiple gland masks")
    if not any(k == "t2" for k, _, _ in candidates) or not any(
        k.startswith("adc") for k, _, _ in candidates
    ):
        for item in discover_dicom_series(case):
            if item["modality"]:
                candidates.append(
                    (
                        item["modality"],
                        (item["description"] + " " + item["protocol"]).lower(),
                        item,
                    )
                )

    def choose(key):
        options = []
        for kind, text, source in candidates:
            if not kind.startswith(key):
                continue
            axial = any(token in text for token in ("ax", "tra"))
            rank = (isinstance(source, Path), kind == "adc_reg", axial)
            options.append((rank, kind, source))
        if not options:
            raise ValueError(f"Missing {key} sequence")
        best = max(row[0] for row in options)
        matches = [row for row in options if row[0] == best]
        if len(matches) != 1:
            raise ValueError(
                f"Ambiguous {key} selection. Keep one series for this exam."
            )
        _, kind, source = matches[0]
        output = folder / (kind + ".nii.gz")
        if isinstance(source, Path):
            convert_volume_to_nifti(source, output)
            label = str(source.relative_to(case))
        else:
            dicom_to_nifti(source, output)
            label = source["series_id"]
        return output, label

    t2, t2_source = choose("t2")
    adc, adc_source = choose("adc")
    return t2, adc, masks[0] if masks else None, dict(t2=t2_source, adc=adc_source)
