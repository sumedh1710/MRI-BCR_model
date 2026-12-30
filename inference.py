"""Score one prostate MRI exam per patient folder."""

import argparse
import csv
import json
from pathlib import Path
import sys
import torch
import yaml
from classification.predict_bcr import load_classifier, predict, read_threshold
from feature_extraction.extract_embeddings import FeatureExtractor
from preprocessing.sequence_selector import select
from preprocessing.prepare_roi import prepare
from preprocessing.preprocess_mri import pack_nifti, read_packed


def segment(t2, folder, network, device):
    from preprocessing.gland_segmentation import segment as run

    return run(t2, folder, network, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path)
    source.add_argument("--packed", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.yaml")
    )
    parser.add_argument(
        "--aligned",
        action="store_true",
        help="ADC is already aligned in physical space",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    paths = {
        k: args.config.parent / v
        for k, v in yaml.safe_load(args.config.read_text()).items()
    }
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        parser.error("Use a new or empty output folder")
    if args.data_dir:
        if out.resolve().is_relative_to(args.data_dir.resolve()):
            parser.error("Keep results outside the input directory")
        cases = sorted(
            p
            for p in args.data_dir.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )
        if not cases:
            parser.error("No patient subfolders")
    else:
        cases = [args.packed]
    for key in ["encoder", "classifier"] + ([] if args.packed else ["reference"]):
        if not paths[key].is_file():
            parser.error(f"Missing {paths[key]}. See weights/README.md")
    encoder = FeatureExtractor(paths["encoder"], device)
    classifier = load_classifier(paths["classifier"])
    threshold = None
    if paths["protocol"].is_file():
        threshold = read_threshold(paths["protocol"])
    else:
        print("RP protocol missing. Reporting scores only.", file=sys.stderr)
    if args.data_dir:
        from preprocessing.normalization import read_reference

        reference = read_reference(paths["reference"])
    out.mkdir(parents=True, exist_ok=True)
    network = None
    failures = 0
    with (out / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["patient_id", "bcr_score", "prediction", "threshold", "status", "error"]
        )
        for case in cases:
            patient = case.stem if args.packed else case.name
            try:
                if args.packed:
                    packed = read_packed(case)
                else:
                    folder = out / "cases" / patient
                    folder.mkdir(parents=True)
                    t2, adc, mask, selection = select(case, folder)
                    aligned = args.aligned or adc.name.startswith("adc_reg")
                    selection.update(
                        mask=str(mask.relative_to(case)) if mask else "automatic",
                        registration="already aligned" if aligned else "rigid",
                    )
                    (folder / "selection.json").write_text(
                        json.dumps(selection, indent=2)
                    )
                    if mask is None:
                        if not paths["gland"].is_file():
                            raise FileNotFoundError(
                                f"Provide a gland mask or {paths['gland']}"
                            )
                        if network is None:
                            from models.gland_unet import build_gland_model

                            network = build_gland_model(paths["gland"], device)
                        mask = segment(t2, folder, network, device)
                    triplet = prepare(t2, adc, mask, folder, reference, aligned)
                    packed = pack_nifti(*triplet, device)
                score = predict(encoder(packed), classifier)
                label = int(score >= threshold) if threshold is not None else None
                writer.writerow([patient, score, label, threshold, "ok", ""])
                print(patient, score, flush=True)
            except Exception as exc:
                failures += 1
                writer.writerow([patient, None, None, threshold, "failed", str(exc)])
                print(patient, exc, file=sys.stderr)
            stream.flush()
    if failures:
        sys.exit(f"{failures} of {len(cases)} cases failed. Review predictions.csv")


if __name__ == "__main__":
    main()
