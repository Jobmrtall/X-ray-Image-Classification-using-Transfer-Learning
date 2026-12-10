# Chest X-ray Classification with Transfer Learning

**Three-class classification of chest radiographs (COVID-19, Normal, Pneumonia) using a DenseNet-121 pretrained on
chest X-rays. Predictions come with calibrated confidence, Grad-CAM visual explanations and an interactive
dashboard.**

[![Live app](https://img.shields.io/badge/Live%20app-Streamlit-ff4b4b?logo=streamlit&logoColor=white)](https://eyob-xray-classifier.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white)
![torchxrayvision](https://img.shields.io/badge/torchxrayvision-DenseNet--121-6a5acd)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-ff4b4b?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/license-AGPL--3.0-informational)

**Live dashboard:** [eyob-xray-classifier.streamlit.app](https://eyob-xray-classifier.streamlit.app)

> **Research and portfolio project. Not a medical device and not intended for diagnosis.**

---

## Overview

Chest radiography is the most widely used imaging test for respiratory disease. Deep learning can help with triage,
but medical imaging models have well-known failure modes: shortcuts in the data, overconfident probabilities and
opaque decisions. This project builds a transfer-learning classifier that addresses each of these directly. It
audits the data for leakage, calibrates the model's confidence, reports uncertainty around its metrics, and shows
the image regions behind each prediction.

**Data:** Kaggle *Chest X-ray (Covid-19 & Pneumonia)*, with 6,432 frontal radiographs (5,144 for training and
1,288 for testing) in three classes.

## Highlights

- **Domain-specific transfer learning.** The backbone is pretrained on chest radiographs (torchxrayvision), not on
  everyday photographs.
- **Data audit.** Exact duplicates are removed inside the training set and between the training and test sets. A
  source bias between the classes is identified and documented.
- **Two-stage fine-tuning,** with class-weighted loss for a 1 : 2.7 : 7.4 class imbalance.
- **Trustworthy outputs.** Temperature-scaled probabilities, bootstrap 95% confidence intervals, and per-class
  sensitivity, specificity and ROC AUC.
- **Explainability.** A Grad-CAM heat map for every prediction in the dashboard.

## Approach

| Stage | Method |
|---|---|
| **Data audit** | MD5 hashing removes exact duplicate images within the training set, and any training image also present in the test set. The test set is never altered. |
| **Splitting** | Stratified 85 / 15 split of the training set into training and validation. The test set is used once, for the final evaluation. |
| **Pre-processing** | Grayscale, 224 × 224, scaled to the [-1024, 1024] intensity range of the pretrained weights. One shared transform serves training and inference. |
| **Augmentation** | The same for every class: mild random crops, ±10° rotation, translation, and brightness/contrast changes. There are no horizontal flips, which would put the heart on the wrong side. |
| **Model** | torchxrayvision DenseNet-121 (`densenet121-res224-all`), pretrained on seven public chest X-ray datasets (NIH, CheXpert, MIMIC-CXR, PadChest and others), with a new dropout + linear head. |
| **Training** | Stage 1 trains the classifier head with the backbone frozen. Stage 2 fine-tunes dense blocks 3–4 at a 10× lower learning rate, with AdamW, cosine annealing, class-weighted cross-entropy with label smoothing, gradient clipping and mixed precision. |
| **Model selection** | Best validation macro-F1, so the minority COVID-19 class weighs as much as the others, with early stopping. |
| **Calibration** | Temperature scaling fitted on validation logits (Guo et al., 2017). |
| **Evaluation** | Accuracy, balanced accuracy and macro-F1 with bootstrap 95% CIs, plus per-class sensitivity, specificity, precision, F1 and one-vs-rest ROC AUC, and a confusion matrix. |
| **Explainability** | Grad-CAM (Selvaraju et al., 2017) on the final convolutional feature map. |

## Results

Evaluated once on the held-out test set of 1,288 images, which was never used for training, model selection or
calibration. The figures in brackets are 95% bootstrap confidence intervals.

| Metric | First version | **Current model** |
|---|---|---|
| Accuracy | 0.880 | **0.908** (0.892–0.923) |
| Macro F1 | 0.830 | **0.898** (0.879–0.917) |
| Balanced accuracy | 0.870 | **0.942** |
| Macro ROC AUC (one vs. rest) | n/a | **0.989** |

**Per class (current model)**

| Class | Sensitivity | Specificity | Precision | F1 | ROC AUC | Test images |
|---|---|---|---|---|---|---|
| COVID-19 | 1.000 | 0.980 | 0.829 | 0.906 | 1.000 | 116 |
| Normal | 0.943 | 0.919 | 0.791 | 0.860 | 0.983 | 317 |
| Pneumonia | 0.882 | 0.963 | 0.979 | 0.928 | 0.983 | 855 |

**Confusion matrix (rows = actual, columns = predicted)**

| | COVID-19 | Normal | Pneumonia |
|---|---|---|---|
| **COVID-19** | 116 | 0 | 0 |
| **Normal** | 2 | 299 | 16 |
| **Pneumonia** | 22 | 79 | 754 |

**Interpretation**

- **Macro F1 rose from 0.83 to 0.90**, and COVID-19 F1 from 0.72 to 0.91. The minority class benefited most from
  the corrected checkpoint selection and the removal of class-specific augmentation.
- **The main remaining error is Pneumonia predicted as Normal** (79 of 855 images). Pneumonia sensitivity is 0.88,
  and this is the error with the greatest clinical cost.
- **The perfect COVID-19 separation (AUC 1.000) should be read with caution.** COVID-19 images come from different
  (mostly adult) sources than the paediatric Normal and Pneumonia images, so part of this separation probably
  reflects source differences rather than disease (see [Limitations](#limitations)).
- Training removed 31 duplicate images and found no overlap between the training and test sets. Early stopping
  selected fine-tuning epoch 16 of 21, and the fitted temperature (0.53) sharpens the probabilities, which label
  smoothing had made underconfident.

## Interactive dashboard

| Page | Purpose |
|---|---|
| **Classify X-rays** | Upload one or more radiographs to get calibrated class probabilities, a Grad-CAM overlay with adjustable opacity, flags on low-confidence predictions, and a CSV export. |
| **Model performance** | Headline metrics with 95% CIs, a per-class table, confusion matrix, ROC curves, training curves, confidence of correct vs. incorrect predictions, and a list of misclassified images. |
| **Model card** | Intended use, data, method, explanation approach and known limitations. |

## Project evolution

The first version, a single Colab notebook, is preserved in
[`notebooks/01_transfer_learning_original.ipynb`](notebooks/01_transfer_learning_original.ipynb). The current version
changes it in these ways:

- **Checkpoint selection fixed.** The early-stopping logic stored live references to the weights, so the model
  that was kept was the final epoch, not the best one.
- **Shortcut removed.** Blur and extra augmentation were applied only to COVID-19 images, which lets a network learn
  "blurry means COVID". The augmentation is now identical for every class.
- **Evaluation extended.** It adds a leakage audit, calibration, confidence intervals, specificity and AUC, and
  replaces a broken AUC cell.
- **Engineering.** The notebook is restructured into a tested Python package, a training CLI, a GPU training
  notebook and a dashboard.

## Limitations

- **Source bias.** The Normal and Pneumonia images (1,583 and 4,273) match the paediatric Guangzhou dataset
  (Kermany et al., 2018), while most COVID-19 images come from adults. A classifier can separate the classes by age,
  scanner or text markers rather than by disease, so high accuracy on this test set does not mean it will work in
  other hospitals.
- **Narrow label set.** Other findings, such as tuberculosis, effusion, masses or devices, are forced into one of
  three classes.
- **No external or prospective validation.** The model has not been evaluated in any clinical population, including
  Ethiopian settings.
- **Grad-CAM shows where the model looked, not why.** The heat maps can highlight artefacts.

**Next steps:** external validation on an independent adult cohort, explicit testing for shortcut features (for
example, masking text and borders), and a broader label set.

## Tech stack

Python · PyTorch · torchvision · torchxrayvision · scikit-learn · pandas · Plotly · Streamlit · pytest

## Repository structure

```
├── streamlit_app.py              # Interactive dashboard
├── src/xray_classifier/
│   ├── data.py                   # Indexing, duplicate audit, transforms, data loaders
│   ├── model.py                  # Network, checkpoints, calibration, Grad-CAM
│   ├── train.py                  # Two-stage training pipeline
│   └── evaluate.py               # Metrics, bootstrap CIs, checkpoint evaluation
├── notebooks/
│   ├── train_on_colab.ipynb      # GPU training notebook
│   └── 01_transfer_learning_original.ipynb
├── models/                       # Checkpoint, metrics, training history, test predictions
└── tests/                        # Unit tests (no data or GPU required)
```

## References

- Cohen, J. P. et al. (2022). TorchXRayVision: A library of chest X-ray datasets and models. *MIDL*.
- Kermany, D. et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell*, 172(5).
- Guo, C. et al. (2017). On calibration of modern neural networks. *ICML*.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.

## Author

**Eyob Mulugeta**, Registered Nurse and MSc candidate in Public Health Data Science, Addis Ababa University ·
[GitHub](https://github.com/Jobmrtall)

## License

[GNU AGPL-3.0](LICENSE)
