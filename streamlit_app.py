"""Chest X-ray Analysis: COVID-19 / Normal / Pneumonia classification with Grad-CAM explanations."""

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

import ui  # noqa: E402
from xray_classifier import config as C  # noqa: E402

st.set_page_config(page_title="Chest X-ray Analysis", page_icon="🩻", layout="wide")
ui.inject_css()

NAMES = [C.DISPLAY_NAMES[c] for c in C.CLASSES]
HL = {"COVID-19": "hl-red", "Pneumonia": "hl-red", "Normal": "hl-green"}
DISCLAIMER = ("<b>Research and teaching demo.</b> Not a medical device and not for diagnosis. "
              "Results must be interpreted by a qualified clinician or radiologist.")
LOW_CONFIDENCE = 0.6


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
    st.warning("No trained model found in `models/`. Train it with `notebooks/train_on_colab.ipynb` and add "
               "the four output files to `models/`.")


def heat_overlay(gray: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a Grad-CAM map (values 0-1) over a grayscale image with a blue-yellow-red scale."""
    cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(gray.size, Image.BILINEAR)) / 255.0
    stops = np.array([[0.0, 0, 0, 130], [0.35, 0, 120, 255], [0.6, 255, 230, 0], [1.0, 220, 20, 20]])
    rgb = np.stack([np.interp(cam, stops[:, 0], stops[:, i]) for i in (1, 2, 3)], -1)
    base = np.asarray(gray.convert("RGB"), dtype=float)
    weight = (alpha * np.clip(cam * 1.4, 0, 1))[..., None]
    return Image.fromarray((base * (1 - weight) + rgb * weight).astype(np.uint8))


# ---------------------------------------------------------------- result cards
def conclusions_html(probs: np.ndarray, show_cam: bool, colourful: bool = False) -> str:
    order = np.argsort(probs)[::-1]
    top, second, third = (NAMES[i] for i in order)
    p = probs[order]
    items = [
        f'The model\'s most likely reading is <span class="hl {HL[top]}">{top.lower() if top != "COVID-19" else top}</span>, '
        f'with <span class="u">{p[0]:.0%} calibrated confidence</span>.',
        f'Other classes: {second} {p[1]:.0%}, {third} {p[2]:.0%}.',
    ]
    if show_cam:
        items.append('Warm areas on the <span class="u">Grad-CAM heat map</span> mark the regions that most '
                     'influenced this prediction. They are not outlines of disease.')
    if colourful:
        items.append('<span class="hl hl-amber">This image contains colour</span>, which chest X-rays do not. '
                     'The model only works on radiographs, so this result is not meaningful.')
    if p[0] < LOW_CONFIDENCE:
        items.append(f'<span class="hl hl-amber">Low confidence</span>: the image may be ambiguous, of poor '
                     f'quality, or unlike the images the model was trained on.')
    body = "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>" + ui.prob_bars(NAMES, probs)
    chip = f"{p[0]:.0%} confidence"
    return ui.card("Chest X-ray: Conclusions", body, chip=chip)


def next_steps_html(probs: np.ndarray) -> str:
    k = int(probs.argmax())
    top, conf = NAMES[k], float(probs[k])
    steps = []
    if conf < LOW_CONFIDENCE:
        steps.append(ui.step("scan", "amber", "Uncertain result", "Radiologist interpretation recommended",
                             "Reason: the top classes are close, so the model is unsure"))
    if top == "COVID-19":
        steps += [
            ui.step("lungs", "red", "Clinical assessment", "Prompt review by a clinician advised",
                    "Reason: pattern consistent with COVID-19 (model output)"),
            ui.step("flask", "amber", "Laboratory confirmation", "An X-ray alone cannot confirm COVID-19",
                    "Reason: diagnosis relies on PCR or antigen testing"),
        ]
    elif top == "Pneumonia":
        steps += [
            ui.step("lungs", "red", "Clinical assessment", "Prompt review by a clinician advised",
                    "Reason: pattern consistent with pneumonia (model output)"),
            ui.step("scan", "amber", "Radiologist read", "Formal interpretation recommended",
                    "Reason: the model cannot assess other findings, such as effusion or TB"),
        ]
    else:
        steps += [
            ui.step("lungs", "green", "No pattern flagged",
                    "No COVID-19 or pneumonia pattern found by the model",
                    "Reason: Normal was the most likely class"),
            ui.step("pulse", "amber", "Symptoms still matter", "Seek care if symptoms persist or worsen",
                    "Reason: the model only distinguishes three classes"),
        ]
    return ui.card("Suggested next steps", "".join(steps),
                   foot="Generated from the model output only. Not a diagnosis or a referral.")


# ---------------------------------------------------------------- pages
def page_classify():
    ui.hero("AI-assisted chest radiograph analysis · research demo", "Chest X-ray Analysis",
            "Upload a frontal chest X-ray. A DenseNet-121 trained on chest radiographs estimates whether it "
            "shows COVID-19, pneumonia or a normal chest, and highlights the regions behind its decision.",
            notice=DISCLAIMER)
    model, ckpt = get_model()
    if model is None:
        no_model_message()
        return

    from xray_classifier.data import eval_transform, load_grayscale
    from xray_classifier.model import grad_cam, predict_proba

    st.write("")
    files = st.file_uploader("Upload chest X-ray images (PNG or JPG)", type=["png", "jpg", "jpeg"],
                             accept_multiple_files=True)
    c1, c2, _ = st.columns([1, 1, 1])
    show_cam = c1.toggle("Show Grad-CAM heat map", value=True)
    alpha = c2.slider("Heat map opacity", 0.1, 0.9, 0.45, disabled=not show_cam)
    if not files:
        return

    transform = eval_transform()
    rows = []
    for f in files:
        rgb = np.asarray(Image.open(f).convert("RGB"), dtype=np.int16)
        colourful = float(np.abs(rgb - rgb.mean(-1, keepdims=True)).mean()) > 12
        f.seek(0)
        gray = load_grayscale(f)
        x = transform(gray)[None]
        probs = predict_proba(model, x, ckpt["temperature"])[0]
        k = int(probs.argmax())
        rows.append({"file": f.name, "prediction": NAMES[k], "confidence": float(probs[k]),
                     **{n: float(p) for n, p in zip(NAMES, probs)}})

        st.html(f'<div class="file-head">{ui.icon("scan", 22)}<span>{ui.esc(f.name)}</span></div>')
        left, right = st.columns([1.1, 1.2], gap="large")
        view = gray.resize((C.IMAGE_SIZE * 3, C.IMAGE_SIZE * 3))
        if show_cam:
            cam, _ = grad_cam(model, x.clone(), k)
            left.image(heat_overlay(view, cam, alpha), width="stretch",
                       caption=f"Grad-CAM: regions supporting “{NAMES[k]}”")
        else:
            left.image(view, width="stretch")
        right.html(conclusions_html(probs, show_cam, colourful))
        right.html(next_steps_html(probs))

    if len(rows) > 1:
        st.subheader("Summary")
        out = pd.DataFrame(rows)
        st.dataframe(out, hide_index=True, width="stretch",
                     column_config={n: st.column_config.ProgressColumn(n, format="%.2f", min_value=0, max_value=1)
                                    for n in NAMES + ["confidence"]})
        st.download_button("Download results (CSV)", out.to_csv(index=False), "xray_predictions.csv", "text/csv")


def page_performance():
    m = get_metrics()
    ui.hero("Evaluation", "Model performance",
            "Scores on a held-out test set that was never used for training, model selection or calibration. "
            "Ranges are 95% bootstrap confidence intervals.")
    if m is None:
        no_model_message()
        return
    t = m["test"]
    if m.get("smoke_test"):
        st.warning("These metrics come from a smoke test, not a real training run.")
    st.write("")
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

    c1, c2 = st.columns(2, gap="large")
    cm = np.array(t["confusion_matrix"])
    pct = cm / cm.sum(1, keepdims=True)
    fig = px.imshow(pct, x=NAMES, y=NAMES, color_continuous_scale=[[0, ui.CARD_2], [1, ui.ACCENT_SOFT]],
                    zmin=0, zmax=1, labels=dict(x="Predicted", y="Actual", color="Row %"), title="Confusion matrix")
    fig.update_traces(text=[[f"{cm[i, j]}<br>{pct[i, j]:.0%}" for j in range(len(NAMES))] for i in range(len(NAMES))],
                      texttemplate="%{text}")
    c1.plotly_chart(ui.style_fig(fig, 420), width="stretch")

    fig = go.Figure()
    for cls, curve in t.get("roc_curves", {}).items():
        name = C.DISPLAY_NAMES[cls]
        fig.add_scatter(x=curve["fpr"], y=curve["tpr"], mode="lines", line=dict(color=ui.CLASS_COLORS[name], width=2.5),
                        name=f"{name} (AUC {t['per_class'][cls]['auc']:.3f})")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=ui.MUTED), showlegend=False)
    fig.update_layout(title="ROC curves (one class vs rest)", xaxis_title="False positive rate",
                      yaxis_title="True positive rate", legend=dict(x=0.42, y=0.08))
    c2.plotly_chart(ui.style_fig(fig, 420), width="stretch")

    if C.HISTORY_PATH.exists():
        h = pd.read_csv(C.HISTORY_PATH)
        h["step"] = range(1, len(h) + 1)
        c1, c2 = st.columns(2, gap="large")
        for col, metric, title in [(c1, "loss", "Loss"), (c2, "f1", "Macro F1")]:
            long = h.melt(id_vars=["step", "stage"], value_vars=[f"train_{metric}", f"val_{metric}"],
                          var_name="split", value_name=metric)
            long["split"] = long["split"].str.split("_").str[0].str.capitalize()
            fig = px.line(long, x="step", y=metric, color="split", markers=True, title=f"Training curve: {title}",
                          labels={"step": "Epoch (head training, then fine-tuning)"},
                          color_discrete_map={"Train": ui.MUTED, "Val": ui.ACCENT_SOFT})
            fig.add_vline(x=(h["stage"] == "head").sum() + 0.5, line_dash="dot", line_color=ui.MUTED)
            col.plotly_chart(ui.style_fig(fig, 380), width="stretch")

    if C.PREDICTIONS_PATH.exists():
        p = pd.read_csv(C.PREDICTIONS_PATH)
        p["confidence"] = p[[f"p_{c}" for c in C.CLASSES]].max(1)
        p["outcome"] = np.where(p["label"] == p["predicted"], "Correct", "Wrong")
        fig = px.histogram(p, x="confidence", color="outcome", nbins=30, barmode="overlay",
                           color_discrete_map={"Correct": ui.ACCENT_SOFT, "Wrong": ui.RED},
                           title="Confidence of correct and wrong test predictions")
        st.plotly_chart(ui.style_fig(fig, 380), width="stretch")
        with st.expander("Misclassified test images"):
            wrong = p[p["outcome"] == "Wrong"].sort_values("confidence", ascending=False)
            st.dataframe(wrong[["image", "label", "predicted", "confidence"]], hide_index=True, width="stretch")


def page_about():
    m = get_metrics() or {}
    d = m.get("data", {})
    removed = (f" ({d.get('train_internal_duplicates_removed', 0)} duplicates and "
               f"{d.get('train_test_overlap_removed', 0)} train/test overlaps removed in the last run)") if d else ""
    ui.hero("Documentation", "Model card",
            "What the model does, how it was built and evaluated, and where it should not be trusted.")
    st.write("")
    left, right = st.columns(2, gap="large")
    left.html(ui.card("Task and data", f"""<ul>
<li>Three-class classification of frontal chest X-rays: <span class="u">COVID-19</span>, <span class="u">Normal</span>, <span class="u">Pneumonia</span>.</li>
<li>Kaggle <i>Chest X-ray (Covid-19 &amp; Pneumonia)</i>: 6,432 images (5,144 train, 1,288 test).</li>
<li>Exact duplicates are removed from training, along with any training image that also appears in the test set{removed}.</li>
<li>The training images are split 85/15 into training and validation sets, stratified by class.</li></ul>"""))
    left.html(ui.card("Model and training", """<ul>
<li>DenseNet-121 pretrained by <span class="u">torchxrayvision</span> on seven public chest X-ray datasets (NIH, PadChest, CheXpert, MIMIC-CXR and others), with a new dropout + linear head.</li>
<li>Stage 1 trains the head only. Stage 2 fine-tunes dense blocks 3–4 at a 10× lower learning rate, using AdamW, a cosine schedule, class-weighted loss with label smoothing, and mixed precision.</li>
<li>The epoch with the best validation macro-F1 is kept, with early stopping. Temperature scaling then calibrates the confidence scores.</li>
<li>The same augmentation is used for every class. There are no horizontal flips, because they would put the heart on the wrong side.</li></ul>"""))
    right.html(ui.card("Known limitations", """<ul>
<li><span class="hl hl-red">Source bias</span>: the Normal and Pneumonia images match the paediatric Guangzhou dataset (Kermany et al., 2018), while most COVID-19 images come from adults. The model can learn age, scanner or text-marker differences instead of disease.</li>
<li>Only three classes. Other findings, such as TB, effusion, masses or devices, are forced into one of them.</li>
<li>No external or prospective validation, including in Ethiopian clinical settings.</li>
<li><span class="hl hl-amber">Grad-CAM</span> shows where the model looked, not why. It can highlight artefacts.</li></ul>"""))
    right.html(ui.card("Intended use", f"""<ul>
<li>Education and portfolio demonstration of transfer learning, calibration and explainability.</li>
<li>{DISCLAIMER}</li></ul>""", foot='Built by <b>Eyob Mulugeta</b> · <a href="https://github.com/Jobmrtall/X-ray-Image-Classification-using-Transfer-Learning" style="color:#9AA8FF">Source code</a>'))


pg = st.navigation([
    st.Page(page_classify, title="Classify X-rays", icon=":material/radiology:", url_path="classify", default=True),
    st.Page(page_performance, title="Model performance", icon=":material/insights:", url_path="performance"),
    st.Page(page_about, title="Model card", icon=":material/info:", url_path="model-card"),
])
pg.run()
