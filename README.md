# Prostate MRI inference for biochemical recurrence

This code estimates a biochemical recurrence (BCR) score after radical prostatectomy from preoperative prostate MRI. It uses the frozen Run-2 Swin encoder and logistic regression classifier developed on the Indiana University(IU) radical prostectomy data.

For each patient, start with **one axial T2-weighted scan and one ADC map from the same exam**. If you have a whole-gland mask, the code can use it. Otherwise it segments the gland from T2W. You do not need a lesion annotation, high b-value image, clinical variables or outcome label to run inference.


## Set up

Use Python 3.11 or 3.12. Run the commands from the directory containing this README.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The [weights folder](weights/README.md) contains the model files. Run `python check_weights.py` before processing the first exam. The encoder, classifier and Nyúl reference are required for image inference. The gland model is needed only for cases without a mask. The RP protocol supplies the threshold for binary predictions. If it is missing, inference writes continuous scores only.

Edit `config.yaml` to use another location. Relative paths are resolved from that file. Use a compatible CUDA build of PyTorch for GPU inference. You can also pass `--device cpu`.

## First run

Start with a single de-identified exam. Check the selected scans and both overlays before processing the rest of the cohort. Keep each run in its own output directory.

## Arrange the scans

Create one subfolder per patient. The folder name becomes the patient ID in the results. Keep one examination per folder and use de-identified IDs.

| Patient folder | Example files |
| --- | --- |
| `data/001/` | `t2w.nii.gz`, `adc.nii.gz` |
| `data/002/` | `t2w.nii.gz`, `adc_registered.nii.gz`, `gland.nii.gz` |

The selector reads 3D NIfTI, MHA, MHD with its companion data file, or DICOM series in nested directories. For DICOM it looks at the series description and protocol. For volumes it uses filenames. Clearly label T2W and ADC. If equally ranked scans remain, the program flags the patient for review. Keep only the intended pair and rerun.

Supply raw T2W intensities. Applying Nyúl twice changes the input. Use a binary mask on the original T2W grid named gland, gland_mask, prostate_mask or mask with a supported volume extension.

## Run inference

```bash
python inference.py --data-dir data --output-dir results
```

Use a fresh output directory outside the input tree. By default the program rigidly registers ADC to T2W. For an ADC already aligned to T2W, use the filename `adc_registered.nii.gz` or `adc_reg.nii.gz`. Add `--aligned` only if **all** ADC maps are already aligned. These scans are resampled onto the T2W grid without estimating another transform.

For an existing five-channel Run-2 cache, use `python inference.py --packed case.pt --output-dir packed_results`. This bypasses sequence selection, segmentation and image preprocessing.

## Review the output

Open `results/predictions.csv`. Each row contains patient_id, bcr_score, prediction, threshold, status and error. A prediction of 1 means the score reached or exceeded 0.5494770268580418. The development cohort supplied this cutoff at a target specificity of 80%. Specificity on your cohort may differ. If any case fails, the batch finishes the other cases and exits with an error. Check the failed rows before evaluating.

In each patient's results folder, check `selection.json` for the chosen sequences. Open `t2_gland_qc.png` and `adc_gland_qc.png` together. The red contour should follow the prostate on both images. Yellow shows the crop boundary where it falls inside the image. Review the source images if alignment or segmentation looks questionable. Keep the results directory private because it contains MRI volumes and identifiers.

## Evaluate a labeled cohort

Prepare a CSV with one row for every patient in predictions.csv. Use 1 for recurrence and 0 for no recurrence under the same endpoint definition and follow-up criteria as the study. Leave unknown outcomes out of the evaluation cohort.

```csv
patient_id,bcr
001,1
002,0
```

```bash
python evaluate.py --predictions results/predictions.csv --labels labels.csv
```

The evaluator matches IDs, preserves leading zeros and checks for missing or duplicate patients, failed cases and both outcome classes. It uses the fixed threshold recorded during inference. For a scores-only file, supply `--protocol weights/decision_threshold.json`. The evaluator checks the recorded cutoff against the supplied protocol. External labels never determine the cutoff.

The evaluation folder contains three files.

- `metrics.csv` reports sensitivity, specificity, accuracy, balanced accuracy, precision (PPV), NPV, F1, AUROC, average precision and Brier score. Exact 95% binomial intervals accompany sensitivity, specificity, accuracy, PPV and NPV. Undefined metrics are marked NA.
- `confusion_matrix.csv` uses actual outcomes as rows and predicted classes as columns.
- `curves.png` shows ROC and precision–recall curves.

## How images reach the classifier

The gland model runs on T2W at 0.5 mm isotropic spacing. Its cleaned mask is mapped back to the native T2W grid. The frozen Nyúl mapping changes only T2W voxels inside the gland. The crop uses a 3 mm gland margin followed by a 4 mm box margin, each rounded up separately on each axis. All three images use the same bounds with zero padding beyond the image.

Historical preprocessing could expand the box to include annotated tumor outside the gland margin. This two-sequence workflow omits that expansion. Automatic segmentation and rigid registration can also change the inputs compared with manually prepared cases.

The encoder receives T2W, gland-standardized ADC, the gland mask, a 7 mm context mask and a spatial prior on a 0.75 × 0.75 × 2 mm grid. The checkpoint supplies global T2W scaling. The fitted scaler and logistic regression use the resulting 64 features.

The historical pooled internal AUROC of 0.761 came from three-fold out-of-fold predictions on 121 patients with 15 events. Some scans were seen during label-free pretraining. This estimate does not measure performance of the complete automatic pipeline on a new cohort.
