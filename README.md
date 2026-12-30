# MRI-Based Prediction of Biochemical Recurrence Following Radical Prostatectomy

This repository provides the preprocessing, inference and evaluation code for predicting biochemical recurrence (BCR) following radical prostatectomy using preoperative prostate MRI.

The model consists of a self-supervised 3D Swin Transformer encoder and an L2-regularized logistic regression classifier. The classifier was developed using MRI data from patients who underwent radical prostatectomy at Indiana University (IU).

## Installation

Python 3.11 or 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

GPU inference is supported using CUDA-enabled PyTorch. CPU inference is also available.

## Model weights

Download the pretrained model weights and normalization parameters from [Google Drive](INSERT_LINK).

Place the downloaded files in the `weights` directory.

| File | Description |
| --- | --- |
| `swin_encoder.pt` | Pretrained 3D Swin Transformer encoder |
| `bcr_classifier.joblib` | Fitted feature scaler and logistic regression classifier |
| `gland_segmentation.pt` | Prostate gland segmentation model |
| `nyul_reference.json` | Reference landmarks for T2W intensity standardization |
| `decision_threshold.json` | Classification threshold derived from the development cohort |

Verify the model files before running inference.

```bash
python check_weights.py
```

The default file paths can be modified in `config.yaml`.

## Input data

The following MRI sequences are required for each patient.

| Input | Requirement |
| --- | --- |
| Axial T2-weighted MRI (T2W) | Required |
| Apparent diffusion coefficient (ADC) map | Required |
| Whole-prostate gland segmentation | Optional |

Both MRI sequences should correspond to the same examination. In the absence of a provided gland segmentation, the included segmentation model automatically generates a whole-prostate mask from T2W MRI.

Lesion annotations and clinical variables are not required.

The supported input formats include DICOM, NIfTI (.nii, .nii.gz) and MetaImage (.mha, .mhd).

### Directory structure

Organize the imaging data into individual patient directories.

```text
data/
├── Patient_001/
│   ├── t2w.nii.gz
│   └── adc.nii.gz
│
├── Patient_002/
│   ├── t2w.nii.gz
│   ├── adc_registered.nii.gz
│   └── gland.nii.gz
│
└── Patient_003/
    ├── T2W/
    └── ADC/
```

Patient directory names are used as identifiers in the output files.

For DICOM data, the sequence selection module identifies T2W and ADC series using the series description and protocol metadata. For NIfTI and MetaImage inputs, sequences are identified using filenames.

T2W images should be provided before intensity standardization. Existing gland masks should be binary and spatially aligned with the T2W image.

## Image preprocessing

Preprocessing is performed automatically during inference and consists of the following steps.

1. Identification and conversion of T2W and ADC sequences.
2. Whole-prostate gland segmentation using a 3D U-Net, when required.
3. Rigid registration of ADC to T2W MRI.
4. Nyúl histogram standardization of T2W intensities within the prostate gland using the provided reference landmarks.
5. Extraction of the prostate region using a 3 mm gland margin followed by a 4 mm bounding box expansion.
6. Resampling to a voxel spacing of 0.75 × 0.75 × 2.0 mm.
7. ADC intensity clipping at the 0.5th and 99.5th within-gland percentiles, followed by within-gland z-score normalization.

The gland segmentation model operates at an isotropic resolution of 0.5 mm. The resulting segmentation is mapped back to the original T2W image space before subsequent preprocessing.

## Model architecture

The self-supervised 3D Swin Transformer was pretrained using masked image reconstruction and contrastive learning.

The encoder processes T2W MRI, ADC and the prostate gland mask. A 7 mm periprostatic context mask and a spatial attention prior are incorporated during feature extraction.

The frozen encoder generates a 64-dimensional feature representation for each patient. These features are standardized using the fitted feature scaler and passed to a class-balanced, L2-regularized logistic regression classifier for BCR prediction.

## Inference

Run inference on a single cohort using the following command.

```bash
python inference.py \
    --data-dir data \
    --output-dir results
```

For datasets in which all ADC maps have already been registered to T2W MRI, use the `--aligned` argument.

```bash
python inference.py \
    --data-dir data \
    --output-dir results \
    --aligned
```

Individual registered ADC maps can also be identified using the filenames `adc_registered.nii.gz` or `adc_reg.nii.gz`.

For CPU inference, specify `--device cpu`.

## Output

Patient-level predictions are saved in `results/predictions.csv`.

| Column | Description |
| --- | --- |
| `patient_id` | Patient identifier |
| `bcr_score` | Continuous BCR prediction score |
| `prediction` | Binary BCR prediction |
| `threshold` | Classification threshold |
| `status` | Inference status |
| `error` | Processing error, if applicable |

The classification threshold of approximately 0.5495 was determined using out-of-fold predictions from the development cohort, targeting 80% specificity. The same threshold is applied during external evaluation.

A prediction of 1 indicates predicted biochemical recurrence, while 0 indicates predicted absence of recurrence.

### Quality control

The following files are generated for each patient.

| File | Description |
| --- | --- |
| `selection.json` | Selected MRI sequences and registration status |
| `t2_gland_qc.png` | Prostate segmentation overlay on T2W MRI |
| `adc_gland_qc.png` | Prostate segmentation overlay on ADC |

The red contour represents the prostate gland boundary, and the yellow contour represents the bounding box.

Visual assessment of gland segmentation and ADC registration is recommended before evaluating model performance.

## Evaluation

For datasets with known BCR outcomes, provide a CSV file containing patient identifiers and binary recurrence labels.

```csv
patient_id,bcr
Patient_001,1
Patient_002,0
Patient_003,0
```

A label of 1 denotes biochemical recurrence and 0 denotes absence of recurrence.

Patient identifiers must correspond to those in the prediction file.

```bash
python evaluate.py \
    --predictions results/predictions.csv \
    --labels labels.csv
```

The following evaluation metrics are calculated.

- Area under the receiver operating characteristic curve (AUROC)
- Average precision (AP)
- Sensitivity
- Specificity
- Accuracy
- Balanced accuracy
- Positive predictive value (PPV)
- Negative predictive value (NPV)
- F1 score
- Brier score

Exact 95% binomial confidence intervals are calculated for sensitivity, specificity, accuracy, PPV and NPV.

Evaluation results are saved in `results/evaluation/`.

| File | Description |
| --- | --- |
| `metrics.csv` | Classification performance metrics |
| `confusion_matrix.csv` | Confusion matrix |
| `curves.png` | ROC and precision-recall curves |

## Model development and internal validation

The BCR classifier was developed using 121 patients from two Indiana University radical prostatectomy cohorts, including 15 patients with biochemical recurrence.

Internal evaluation was performed using three-fold cross-validation, with folds balanced by cohort and recurrence status.

| Metric | Performance |
| --- | ---: |
| AUROC | 0.761 |
| Average precision | 0.420 |
| Brier score | 0.200 |

Performance estimates were calculated using pooled out-of-fold predictions. A subset of the MRI examinations was included in self-supervised pretraining without BCR labels.

The distributed classifier was subsequently fitted using all 121 patients.

The inference pipeline supports automated gland segmentation and gland-based cropping without lesion annotations. During model development, available lesion annotations were also used to extend the cropping region when necessary. These preprocessing differences should be considered when interpreting external validation results.

## Research use

This repository is intended for research and independent model evaluation. The prediction scores have not been established as calibrated estimates of individual recurrence risk. The model has not been validated for clinical decision-making.
