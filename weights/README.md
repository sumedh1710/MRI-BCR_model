## Model files

Keep the following files together. The first three hold the fitted models. The two JSON files contain the frozen intensity reference and decision threshold.

| File | Purpose |
| --- | --- |
| `swin_encoder.pt` | Epoch 110 encoder and T2W scaling |
| `bcr_classifier.joblib` | Fitted 64-feature scaler and logistic regression |
| `gland_segmentation.pt` | Whole-gland segmentation from T2W |
| `nyul_reference.json` | Eleven intensity landmarks shared across patients |
| `decision_threshold.json` | RP operating threshold, 0.5494770268580418 |

Run `python check_weights.py` from the project root. The check reads the release checksums, loads the two networks on CPU and checks the classifier and JSON values. A successful check confirms file compatibility. Use the QC images to assess individual exams.

Only load joblib files from a trusted source. Use scikit-learn 1.9.0 for the distributed classifier. If you see a version warning or a missing multi_class attribute, check which Python environment is active and reinstall the pinned dependencies there.
