"""Check the five release files before running a cohort."""

from pathlib import Path
import argparse
import hashlib
import torch
import yaml
import numpy as np
from classification.predict_bcr import load_classifier, predict, read_threshold
from feature_extraction.extract_embeddings import FeatureExtractor
from models.gland_unet import build_gland_model
from preprocessing.normalization import read_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.yaml")
    )
    args = parser.parse_args()
    root = args.config.parent
    paths = {k: root / v for k, v in yaml.safe_load(args.config.read_text()).items()}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = root / "SHA256SUMS"
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            expected, name = line.split("  ", 1)
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"File changed since packaging: {name}")
    device = torch.device("cpu")
    encoder = FeatureExtractor(paths["encoder"], device)
    if not np.allclose(
        [encoder.stats["shift"], encoder.stats["scale"]], [369.75, 252.0]
    ):
        raise ValueError("Unexpected T2W scale")
    build_gland_model(paths["gland"], device)
    read_reference(paths["reference"])
    threshold = read_threshold(paths["protocol"])
    if abs(threshold - 0.5494770268580418) > 1e-12:
        raise ValueError("Unexpected RP operating threshold")
    model = load_classifier(paths["classifier"])
    scaler, clf = model[0], model[1]
    if (
        not np.all(scaler.n_samples_seen_ == 121)
        or clf.solver != "liblinear"
        or clf.class_weight != "balanced"
        or clf.C != 1.0
    ):
        raise ValueError("Unexpected classifier settings")
    if not all(
        np.isfinite(a).all()
        for a in [clf.coef_, clf.intercept_, scaler.mean_, scaler.scale_]
    ) or np.any(scaler.scale_ <= 0):
        raise ValueError("Invalid fitted parameters")
    predict(np.zeros(64), model)
    print("Both networks loaded. Classifier, reference and threshold checks passed.")


if __name__ == "__main__":
    main()
