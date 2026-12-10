"""Chest X-ray Classifier: COVID-19 / Normal / Pneumonia, with Grad-CAM explanations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / "src"))

from xray_classifier import config as C  # noqa: E402

st.set_page_config(page_title="Chest X-ray Classifier", page_icon="🩻", layout="wide")

ACCENT = "#2563EB"
CLASS_COLORS = {"COVID-19": "#EF4444", "Normal": "#10B981", "Pneumonia": "#F59E0B"}
NAMES = [C.DISPLAY_NAMES[c] for c in C.CLASSES]
px.defaults.template = "plotly_white"
DISCLAIMER = ("Research and teaching demo only. Not a medical device and not for diagnosis. "
              "Always rely on a qualified clinician and radiologist.")


# ---------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Loading model...")
def get_model():
    if not C.CHECKPOINT_PATH.exists():
        return None, None
    from xray_classifier.model import load_checkpoint
    return load_checkpoint(C.CHECKPOINT_PATH, "cpu")


@st.cache_data
def get_metrics():
    if not C.METRICS_PATH.exists():
        return None
    return json.loads(C.METRICS_PATH.read_text())


def no_model_message():
    st.warning("No trained model found in `models/`. Train it once with "
               "`notebooks/train_on_colab.ipynb` (about 20–40 minutes on a free Colab GPU), "
               "then add `models/xray_densenet121.pt`, `metrics.json`, `history.csv` and "
               "`test_predictions.csv` to the repository.")


def heat_overlay(gray: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a Grad-CAM map (values 0-1) over a grayscale image with a blue-yellow-red scale."""
    cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(gray.size, Image.BILINEAR)) / 255.0
    stops = np.array([[0.0, 0, 0, 130], [0.35, 0, 120, 255], [0.6, 255, 230, 0], [1.0, 220, 20, 20]])
    rgb = np.stack([np.interp(cam, stops[:, 0], stops[:, i]) for i in (1, 2, 3)], -1)
    base = np.asarray(gray.convert("RGB"), dtype=float)
    weight = (alpha * np.clip(cam * 1.4, 0, 1))[..., None]
    return Image.fromarray((base * (1 - weight) + rgb * weight).astype(np.uint8))


# ---------------------------------------------------------------- pages
def page_classify():
    st.title("Chest X-ray classifier")
    st.caption("Upload frontal chest X-rays (PNG or JPG). The model estimates whether each one shows "
               "COVID-19 pneumonia, other pneumonia, or a normal chest, and highlights the regions "
               "that drove the prediction.")
    st.error(DISCLAIMER, icon=":material/medical_information:")

    model, ckpt = get_model()
    if model is None:
        no_model_message()
        return

    from xray_classifier.data import eval_transform, load_grayscale
    from xray_classifier.model import grad_cam, predict_proba

    files = st.file_uploader("X-ray images", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
    c1, c2 = st.columns(2)
    show_cam = c1.toggle("Show Grad-CAM heat map", value=True)
    alpha = c2.slider("Heat map opacity", 0.1, 0.9, 0.45, disabled=not show_cam)
    if not files:
        st.info("Upload one or more images to start.")
        return

    transform = eval_transform()
    rows = []
    for f in files:
        gray = load_grayscale(f)
        x = transform(gray)[None]
        probs = predict_proba(model, x, ckpt["temperature"])[0]
        k = int(probs.argmax())
        rows.append({"file": f.name, "prediction": NAMES[k], "confidence": float(probs[k]),
                     **{n: float(p) for n, p in zip(NAMES, probs)}})

        st.divider()
        st.subheader(f.name)
        a, b, c = st.columns([1, 1, 1.1])
        a.image(gray.resize((C.IMAGE_SIZE * 2, C.IMAGE_SIZE * 2)), caption="Input", width="stretch")
        if show_cam:
            cam, _ = grad_cam(model, x.clone(), k)
            b.image(heat_overlay(gray.resize((C.IMAGE_SIZE * 2, C.IMAGE_SIZE * 2)), cam, alpha),
                    caption=f"Regions supporting “{NAMES[k]}”", width="stretch")
        c.metric("Prediction", NAMES[k], f"{probs[k]:.0%} confidence", delta_color="off")
        fig = go.Figure(go.Bar(x=probs, y=NAMES, orientation="h", text=[f"{p:.1%}" for p in probs],
                               textposition="auto", marker_color=[CLASS_COLORS[n] for n in NAMES]))
        fig.update_layout(xaxis=dict(range=[0, 1], tickformat=".0%"), height=220,
                          margin=dict(l=10, r=10, t=10, b=10))
        c.plotly_chart(fig, width="stretch", key=f"p_{f.name}")
        if probs[k] < 0.6:
            c.warning("Low confidence: the model is unsure between classes.")

    if len(rows) > 1:
        st.divider()
        st.subheader("Summary")
        out = pd.DataFrame(rows)
        st.dataframe(out, hide_index=True, width="stretch",
                     column_config={n: st.column_config.ProgressColumn(n, format="%.2f", min_value=0, max_value=1)
                                    for n in NAMES + ["confidence"]})
        st.download_button("Download results (CSV)", out.to_csv(index=False), "xray_predictions.csv", "text/csv")


def page_performance():
    st.title("Model performance")
    m = get_metrics()
    if m is None:
        no_model_message()
        return
    t = m["test"]
    if m.get("smoke_test"):
        st.warning("These metrics come from a smoke test, not a real training run.")
    st.caption(f"Held-out test set of {t['n']:,} images, never used for training, tuning or calibration. "
               f"95% confidence intervals from 1,000 bootstrap resamples.")
    k = st.columns(4)
    k[0].metric("Accuracy", f"{t['accuracy']:.1%}", f"CI {t['accuracy_95ci'][0]:.0%}–{t['accuracy_95ci'][1]:.0%}",
                delta_color="off", help="95% bootstrap confidence interval shown below the value")
    k[1].metric("Macro F1", f"{t['macro_f1']:.3f}", f"CI {t['macro_f1_95ci'][0]:.2f}–{t['macro_f1_95ci'][1]:.2f}",
                delta_color="off", help="Average F1 across the three classes, with 95% bootstrap CI")
    k[2].metric("Bal. accuracy", f"{t['balanced_accuracy']:.1%}", help="Mean sensitivity across classes")
    k[3].metric("ROC AUC", f"{t['macro_auc_ovr']:.3f}", help="Macro average, one class vs. rest")

    st.subheader("Per class")
    pc = pd.DataFrame(t["per_class"]).T.rename(index=C.DISPLAY_NAMES)
    pc = pc[["sensitivity", "specificity", "precision", "f1", "auc", "support"]]
    st.dataframe(pc, width="stretch", column_config={
        c: st.column_config.NumberColumn(c.capitalize() if c != "auc" else "ROC AUC", format="%.3f")
        for c in ["sensitivity", "specificity", "precision", "f1", "auc"]} | {
        "support": st.column_config.NumberColumn("Images", format="%d")})

    c1, c2 = st.columns(2)
    cm = np.array(t["confusion_matrix"])
    pct = cm / cm.sum(1, keepdims=True)
    fig = px.imshow(pct, x=NAMES, y=NAMES, color_continuous_scale="Blues", zmin=0, zmax=1,
                    labels=dict(x="Predicted", y="Actual", color="Row %"), title="Confusion matrix")
    fig.update_traces(text=[[f"{cm[i, j]}<br>{pct[i, j]:.0%}" for j in range(len(NAMES))] for i in range(len(NAMES))],
                      texttemplate="%{text}")
    c1.plotly_chart(fig, width="stretch")

    fig = go.Figure()
    for cls, curve in t.get("roc_curves", {}).items():
        name = C.DISPLAY_NAMES[cls]
        fig.add_scatter(x=curve["fpr"], y=curve["tpr"], mode="lines", line=dict(color=CLASS_COLORS[name]),
                        name=f"{name} (AUC {t['per_class'][cls]['auc']:.3f})")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#94A3B8"), showlegend=False)
    fig.update_layout(title="ROC curves (one class vs rest)", xaxis_title="False positive rate",
                      yaxis_title="True positive rate", legend=dict(x=0.45, y=0.08))
    c2.plotly_chart(fig, width="stretch")

    if C.HISTORY_PATH.exists():
        h = pd.read_csv(C.HISTORY_PATH)
        h["step"] = range(1, len(h) + 1)
        c1, c2 = st.columns(2)
        for col, metric, title in [(c1, "loss", "Loss"), (c2, "f1", "Macro F1")]:
            long = h.melt(id_vars=["step", "stage"], value_vars=[f"train_{metric}", f"val_{metric}"],
                          var_name="split", value_name=metric)
            long["split"] = long["split"].str.split("_").str[0].str.capitalize()
            fig = px.line(long, x="step", y=metric, color="split", markers=True, title=f"Training curve: {title}",
                          labels={"step": "Epoch (head training, then fine-tuning)"})
            fig.add_vline(x=(h["stage"] == "head").sum() + 0.5, line_dash="dot", line_color="#94A3B8")
            col.plotly_chart(fig, width="stretch")

    if C.PREDICTIONS_PATH.exists():
        p = pd.read_csv(C.PREDICTIONS_PATH)
        p["confidence"] = p[[f"p_{c}" for c in C.CLASSES]].max(1)
        p["outcome"] = np.where(p["label"] == p["predicted"], "Correct", "Wrong")
        fig = px.histogram(p, x="confidence", color="outcome", nbins=30, barmode="overlay",
                           color_discrete_map={"Correct": ACCENT, "Wrong": "#EF4444"},
                           title="Confidence of correct and wrong test predictions")
        st.plotly_chart(fig, width="stretch")
        with st.expander("Misclassified test images"):
            wrong = p[p["outcome"] == "Wrong"].sort_values("confidence", ascending=False)
            st.dataframe(wrong[["image", "label", "predicted", "confidence"]], hide_index=True, width="stretch")


def page_about():
    m = get_metrics() or {}
    d = m.get("data", {})
    st.title("Model card")
    st.markdown(f"""
**Task.** Three-class classification of frontal chest X-rays: COVID-19, Normal, Pneumonia.

**Data.** Kaggle *Chest X-ray (Covid-19 & Pneumonia)* (6,432 images: 5,144 train and 1,288 test).
Exact duplicate files are removed from training, along with any training image that also appears in test
{f"({d.get('train_internal_duplicates_removed', 0)} and {d.get('train_test_overlap_removed', 0)} removed in the last run)" if d else ""}.
The training images are split 85/15 into training and validation sets, stratified by class.

**Model.** DenseNet-121 pretrained by [torchxrayvision](https://github.com/mlmed/torchxrayvision) on seven
public chest X-ray datasets (NIH, PadChest, CheXpert, MIMIC-CXR, Google, OpenI, RSNA), with a new
dropout + linear head.

**Training.**
1. Train the head only, with the backbone frozen.
2. Fine-tune dense blocks 3–4 at a 10× lower learning rate, using AdamW, a cosine schedule,
   class-weighted cross-entropy with label smoothing, and mixed precision.
3. Keep the epoch with the best validation macro-F1, and stop early.
4. Fit a temperature on validation logits so the confidence scores are calibrated.
5. Evaluate once on the untouched test set.

The same augmentation is used for every class: small crops, rotations, shifts and brightness/contrast
changes. There are no horizontal flips, because they would put the heart on the wrong side.

**Explanations.** Grad-CAM over the last convolutional feature map shows which areas raised the score
for the predicted class. It shows where the model looked, not why, and can highlight artefacts.

**Known limitations.**
- The classes come from different source collections. The Normal and Pneumonia images (1,583 and
  4,273) match the paediatric Guangzhou dataset of Kermany et al. (2018), while COVID-19 images come
  mostly from adults. A model can learn these source differences (age, body size, scanner, text
  markers) instead of disease. High test accuracy on the same
  sources does not prove it will work on X-rays from another hospital.
- Only three classes. Other findings (TB, effusion, cancer, devices) will be forced into one of them.
- Never validated prospectively or in Ethiopian or other clinical populations.

**Intended use.** Education and portfolio demonstration of transfer learning, calibration and
explainability. {DISCLAIMER}

Built by **Eyob Mulugeta** · [Source code](https://github.com/Jobmrtall/X-ray-Image-Classification-using-Transfer-Learning)
""")


pg = st.navigation([
    st.Page(page_classify, title="Classify X-rays", icon=":material/radiology:", url_path="classify", default=True),
    st.Page(page_performance, title="Model performance", icon=":material/insights:", url_path="performance"),
    st.Page(page_about, title="Model card", icon=":material/info:", url_path="model-card"),
])
pg.run()
