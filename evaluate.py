"""Compare patient-level BCR scores with independent binary labels."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
from classification.predict_bcr import read_threshold


def read_table(path):
    table = pd.read_csv(
        path,
        dtype={"patient_id": str},
        keep_default_na=False,
        float_precision="round_trip",
    )
    ids = table.patient_id
    if ids.duplicated().any() or ids.str.strip().eq("").any():
        raise ValueError(f"Missing or duplicate IDs in {path}")
    return table.set_index("patient_id")


def metrics(y, score, threshold):
    tn, fp, fn, tp = confusion_matrix(y, score >= threshold, labels=[0, 1]).ravel()
    rows = []

    def add(name, value, interval=(None, None)):
        rows.append([name, value, *interval])

    def proportion(name, n, d):
        if not d:
            add(name, None)
            return
        add(name, n / d, binomtest(int(n), int(d)).proportion_ci())

    proportion("sensitivity", tp, tp + fn)
    proportion("specificity", tn, tn + fp)
    proportion("accuracy", tp + tn, len(y))
    proportion("precision_ppv", tp, tp + fp)
    proportion("npv", tn, tn + fn)
    add("balanced_accuracy", 0.5 * (tp / (tp + fn) + tn / (tn + fp)))
    add("f1", 2 * tp / (2 * tp + fp + fn))
    add("auroc", roc_auc_score(y, score))
    add("average_precision", average_precision_score(y, score))
    add("brier", brier_score_loss(y, score))
    add("threshold", threshold)
    add("patients", len(y))
    add("events", sum(y))
    return pd.DataFrame(rows, columns=["metric", "value", "lower_95", "upper_95"]), [
        [tn, fp],
        [fn, tp],
    ]


def curves(y, score, path):
    fpr, tpr, _ = roc_curve(y, score)
    precision, recall, _ = precision_recall_curve(y, score)
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    roc.plot(fpr, tpr, color="teal")
    roc.plot([0, 1], [0, 1], "--", color="gray")
    roc.set(
        title=f"ROC    AUC {roc_auc_score(y,score):.3f}",
        xlabel="1 − specificity",
        ylabel="Sensitivity",
    )
    pr.step(recall, precision, where="post", color="purple")
    pr.axhline(y.mean(), ls="--", color="gray")
    pr.set(
        title=f"Precision–recall    AP {average_precision_score(y,score):.3f}",
        xlabel="Recall",
        ylabel="Precision",
    )
    for axis in (roc, pr):
        axis.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    pred = read_table(args.predictions)
    labels = read_table(args.labels)
    if len(pred.index.symmetric_difference(labels.index)):
        parser.error("Patient IDs must match exactly across the two files")
    if "status" in pred and not pred.status.eq("ok").all():
        parser.error("Resolve failed cases before evaluation")
    y = pd.to_numeric(labels.loc[pred.index, "bcr"]).to_numpy()
    scores = pd.to_numeric(pred.bcr_score).to_numpy()
    if set(y) != {0, 1} or not np.all((scores >= 0) & (scores <= 1)):
        parser.error("Expected both binary classes and finite scores in [0,1]")
    threshold = None
    if "threshold" in pred and pred.threshold.ne("").any():
        values = pd.to_numeric(pred.threshold).unique()
        if len(values) != 1 or not 0 < values[0] < 1:
            parser.error("Expected a single fixed threshold")
        threshold = values[0]
    if (
        args.protocol
        or threshold is None
        or (Path(__file__).parent / "weights/decision_threshold.json").is_file()
    ):
        protocol = (
            args.protocol or Path(__file__).parent / "weights/decision_threshold.json"
        )
        if not protocol.is_file():
            parser.error(
                "Missing RP operating point. Supply --protocol with the original RP JSON"
            )
        original = read_threshold(protocol)
        if threshold is not None and abs(original - threshold) > 1e-12:
            parser.error("Threshold conflicts with supplied protocol")
        threshold = original
    table, matrix = metrics(y, scores, threshold)
    out = args.output_dir or args.predictions.parent / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "metrics.csv", index=False, na_rep="NA")
    pd.DataFrame(
        matrix, index=["actual_0", "actual_1"], columns=["predicted_0", "predicted_1"]
    ).to_csv(out / "confusion_matrix.csv")
    curves(y, scores, out / "curves.png")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
