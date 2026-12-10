# Chest X-ray Classification with Transfer Learning

Classifies frontal chest X-rays as **COVID-19**, **Normal** or **Pneumonia** with a DenseNet-121 pretrained on
chest radiographs ([torchxrayvision](https://github.com/mlmed/torchxrayvision)), and shows **Grad-CAM** heat maps
of the regions behind each prediction. It includes an interactive Streamlit dashboard.

> **Not for clinical use.** This is a research and portfolio project. See [Limitations](#limitations).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jobmrtall/X-ray-Image-Classification-using-Transfer-Learning/blob/main/notebooks/train_on_colab.ipynb)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Streamlit](https://img.shields.io/badge/Streamlit-app-ff4b4b)

---

## Dashboard

| Page | What it shows |
|---|---|
| **Classify X-rays** | Upload one or many images. You get calibrated class probabilities, a Grad-CAM overlay with adjustable opacity, low-confidence flags and a CSV export. |
| **Model performance** | Test accuracy and macro-F1 with bootstrap 95% CIs, per-class sensitivity, specificity and AUC, confusion matrix, ROC curves, training curves, confidence of right vs wrong predictions, and a list of misclassified images. |
| **Model card** | Data, method, explanation method, known limitations and intended use. |

## Method

| Step | Detail |
|---|---|
| Data | Kaggle *Chest X-ray (Covid-19 & Pneumonia)*: 5,144 training and 1,288 test images. |
| Leakage checks | Exact duplicate files are removed from training, and so is any training image that also appears in the test set. The test set is never modified. |
| Split | 85 / 15 train / validation, stratified by class. The test set is used once, at the end. |
| Pre-processing | Grayscale, 224 × 224, scaled to the [-1024, 1024] range the pretrained weights expect. One shared function serves training and the app. |
| Augmentation | The same for every class: small random crops, ±10° rotation, shifts, and brightness/contrast changes. There are no horizontal flips, which would be anatomically impossible. |
| Model | torchxrayvision DenseNet-121 (`densenet121-res224-all`) backbone with a new dropout + linear head. |
| Training | Stage 1 trains the head only. Stage 2 fine-tunes dense blocks 3–4 at a 10× lower learning rate, with AdamW, a cosine schedule, class-weighted cross-entropy with label smoothing, gradient clipping and mixed precision. |
| Model selection | Best validation macro-F1, with early stopping (patience 5). |
| Calibration | Temperature scaling fitted on validation logits. |
| Evaluation | Accuracy, balanced accuracy, macro-F1 (bootstrap 95% CI), per-class sensitivity, specificity, precision and F1, one-vs-rest ROC AUC, confusion matrix. |
| Explainability | Grad-CAM on the last convolutional feature map. |

### Changes from the first version

The first version is kept in [`notebooks/01_transfer_learning_original.ipynb`](notebooks/01_transfer_learning_original.ipynb).

- **Early-stopping bug fixed.** The old code stored `model.state_dict()` without copying it. Those tensors keep
  changing during training, so the "best" model was really the last epoch. The best weights are now deep-copied.
- **Removed a class-specific shortcut.** Blur and extra augmentation were applied only to COVID-19 images, which
  lets a network learn "blurry means COVID". All classes now get the same augmentation.
- **Duplicate and leakage checks** between the training and test sets.
- **Selection on macro-F1** rather than loss, so the small COVID-19 class counts as much as the others.
- **Calibrated probabilities, confidence intervals, specificity and AUC.** The broken AUC cell was replaced.
- **Restructured** from a single notebook into a tested Python package, a training script, a Colab notebook and
  an app.

## Results

The original notebook reached 0.88 test accuracy and 0.83 macro-F1, with an F1 of 0.72 on the COVID-19 class.
The refined pipeline writes its test results to `models/metrics.json` after training, and the dashboard shows
them with confidence intervals.

## Project structure

```
├── streamlit_app.py              # Dashboard (entry point for Streamlit Cloud)
├── src/xray_classifier/
│   ├── config.py                 # Classes, image size, paths
│   ├── data.py                   # Indexing, duplicate checks, transforms, loaders
│   ├── model.py                  # Network, checkpoints, calibration, Grad-CAM
│   ├── train.py                  # Two-stage training script
│   └── evaluate.py               # Metrics and checkpoint evaluation
├── notebooks/
│   ├── train_on_colab.ipynb      # One-click GPU training
│   └── 01_transfer_learning_original.ipynb
├── models/                       # Trained checkpoint and metrics (created by training)
├── tests/                        # Fast tests, no data or GPU needed
├── requirements.txt              # App runtime (CPU PyTorch)
└── requirements-train.txt        # Training extras
```

## Quick start

```bash
git clone https://github.com/Jobmrtall/X-ray-Image-Classification-using-Transfer-Learning.git
cd X-ray-Image-Classification-using-Transfer-Learning
pip install -r requirements.txt

# Train (GPU recommended). The data folder must contain train/ and test/, each with COVID19, NORMAL, PNEUMONIA.
PYTHONPATH=src python -m xray_classifier.train --data-dir data

# Run the dashboard
streamlit run streamlit_app.py

# Tests
pip install pytest && pytest -q
```

On Google Colab, use [`notebooks/train_on_colab.ipynb`](notebooks/train_on_colab.ipynb). It trains on a free T4 GPU
and downloads the four files that go in `models/`.

## Deploy to Streamlit Community Cloud

1. Train once, then commit `models/xray_densenet121.pt`, `metrics.json`, `history.csv` and `test_predictions.csv`.
   The checkpoint is about 28 MB, well under GitHub's 100 MB limit.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → choose this repository, branch `main`,
   main file `streamlit_app.py`.
3. Under **Advanced settings**, choose Python 3.12, then **Deploy**. `requirements.txt` installs CPU-only PyTorch.

## Limitations

- **Source bias.** The Normal and Pneumonia images (1,583 and 4,273) match the paediatric Guangzhou dataset of
  Kermany et al. (2018), while COVID-19 images come mostly from adults. A classifier can separate the classes by
  age, scanner or text markers rather than by disease. Good scores here do not mean it will work on another
  hospital's X-rays.
- Only three classes. Other conditions will be forced into one of them.
- There is no external or prospective validation.
- Grad-CAM shows where the model looked, not why. It can highlight artefacts.

## References

- Cohen J.P. et al. *TorchXRayVision: A library of chest X-ray datasets and models.* MIDL 2022.
- Kermany D. et al. *Identifying medical diagnoses and treatable diseases by image-based deep learning.* Cell 2018.
- Guo C. et al. *On calibration of modern neural networks.* ICML 2017.
- Selvaraju R. et al. *Grad-CAM: Visual explanations from deep networks via gradient-based localization.* ICCV 2017.

## Author

**Eyob Mulugeta**, Registered Nurse and MSc candidate in Public Health Data Science, Addis Ababa University.

Licensed under the [GNU AGPL-3.0](LICENSE).
