import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import config

st.set_page_config(page_title="HEAL-XAI Chest X-Ray", page_icon="🫁", layout="wide")
st.markdown("""
<style>
.stApp{background:#0b1026;color:#e6e9ff}
section[data-testid="stSidebar"]{background:#121842}
h1,h2,h3{color:#c7ccff;letter-spacing:-.01em}
.verdict{background:#1a2260;border-left:6px solid #7c83ff;border-radius:10px;padding:16px 20px;margin:8px 0}
.verdict b{font-size:1.6rem;color:#fff}
.note{font-size:.85rem;color:#9aa3e6}
</style>
""", unsafe_allow_html=True)


def show_df(obj, container=st):
    try:
        container.dataframe(obj, width="stretch")
    except Exception:
        container.dataframe(obj, use_container_width=True)


def show_img(img, caption, container=st):
    try:
        container.image(img, caption=caption, width="stretch")
    except Exception:
        container.image(img, caption=caption, use_container_width=True)


@st.cache_resource
def load_model(path, mtime):
    import tensorflow as tf
    return tf.keras.models.load_model(path, compile=False)


def available_models():
    return sorted(config.MODEL_DIR.glob("*.keras")) if config.MODEL_DIR.exists() else []


st.title("Explainable lung disease screening")
st.caption("EfficientNetB0 with HEAL-XAI training and Grad-CAM explanations")
tab_train, tab_pred, tab_perf = st.tabs(["Dataset and training", "Predict", "Model performance"])

# ------------------------------------------------------------------ dataset + training
with tab_train:
    st.subheader("1. Provide your dataset")
    st.write("Upload a .zip of your chest X-ray dataset, or give a folder path on this computer "
             "(better for very large datasets). Supported layouts: `train/val/test` folders, "
             "or just one folder per class (split automatically 70/15/15).")
    src_mode = st.radio("Dataset source", ["Upload .zip", "Folder path on this computer"], horizontal=True)
    zip_file, folder = None, ""
    if src_mode == "Upload .zip":
        zip_file = st.file_uploader("Dataset zip", type=["zip"])
    else:
        folder = st.text_input("Folder path", value=str(config.DATA_DIR))

    if st.button("Load and check dataset", type="primary"):
        from data_utils import discover, extract_zip
        try:
            with st.spinner("Reading dataset and removing corrupt images..."):
                if src_mode == "Upload .zip":
                    if zip_file is None:
                        raise ValueError("Choose a .zip file first.")
                    src = extract_zip(zip_file)
                else:
                    if not Path(folder).is_dir():
                        raise ValueError("That folder does not exist.")
                    src = Path(folder)
                classes, splits, info = discover(src)
            st.session_state["ds"] = (classes, splits, info)
        except Exception as e:
            st.session_state.pop("ds", None)
            st.error(f"Could not use this dataset: {e}")

    if "ds" in st.session_state:
        classes, splits, info = st.session_state["ds"]
        st.success(f"Found {len(classes)} classes: {', '.join(classes)}  |  layout: {info['layout']}"
                   + (f"  |  skipped {info['removed_corrupt']} corrupt files" if info["removed_corrupt"] else ""))
        show_df(pd.DataFrame(info["counts"]))
        counts = pd.Series(info["counts"]["train"])
        if counts.max() > 1.5 * counts.min():
            st.info("Classes are imbalanced. Training oversamples the small classes and augments them; "
                    "HEAL-XAI also raises the loss weight of classes with low recall.")

        st.subheader("2. Train")
        c1, c2, c3 = st.columns(3)
        mode = c1.selectbox("Models to train", ["both", "baseline", "heal"],
                            format_func={"both": "Baseline + HEAL-XAI", "baseline": "Baseline EfficientNetB0 only",
                                         "heal": "HEAL-XAI only"}.get)
        head_ep = c2.number_input("Head epochs", 0, 30, config.HEAD_EPOCHS)
        ft_ep = c3.number_input("Fine-tune epochs", 0, 60, config.FT_EPOCHS)
        st.caption("Training runs on this computer; a GPU makes it much faster. Keep this page open until it finishes.")

        if st.button("Start training"):
            if head_ep + ft_ep == 0:
                st.error("Set at least one epoch.")
            else:
                from trainer import run_many
                bar, status, chart_ph = st.progress(0.0), st.empty(), st.empty()
                history = []
                n_models = 2 if mode == "both" else 1
                done = {"n": 0, "tag": None}

                def progress(d):
                    if done["tag"] is not None and d["tag"] != done["tag"]:
                        done["n"] += 1
                    done["tag"] = d["tag"]
                    history.append({"model": d["tag"], "epoch": d["epoch"], "val_macro_recall": d["val_macro_recall"],
                                    "val_accuracy": d.get("val_accuracy", 0.0), "loss": d["loss"]})
                    bar.progress(min(1.0, (done["n"] + d["epoch"] / d["total"]) / n_models))
                    status.write(f"**{d['tag']}**, {d['phase']} phase, epoch {d['epoch']}/{d['total']}: "
                                 f"loss {d['loss']:.3f}, val accuracy {d.get('val_accuracy', 0):.3f}, "
                                 f"val macro recall {d['val_macro_recall']:.3f}")
                    show_df(pd.DataFrame(history).round(4), chart_ph)

                try:
                    results = run_many(mode, classes, splits, int(head_ep), int(ft_ep), progress)
                    bar.progress(1.0)
                    st.success("Training finished. Open the Predict and Model performance tabs.")
                    st.dataframe(pd.DataFrame({k: {m: v for m, v in r.items() if m != "per_class_recall"}
                                               for k, r in results.items()}).T.round(4))
                except Exception as e:
                    st.error(f"Training stopped: {e}")

# ------------------------------------------------------------------ predict
with tab_pred:
    models = available_models()
    names_file = config.MODEL_DIR / "class_names.json"
    if not models or not names_file.exists():
        st.info("No trained model yet. Train one in the Dataset and training tab.")
    else:
        class_names = json.loads(names_file.read_text())
        with st.sidebar:
            st.header("Prediction settings")
            model_path = st.selectbox("Model", models, index=len(models) - 1, format_func=lambda p: p.stem)
            alpha = st.slider("Heatmap strength", 0.1, 0.9, 0.45)
            explain_choice = st.selectbox("Explain class", ["Predicted class"] + class_names)

        file = st.file_uploader("Upload a chest X-ray", type=["png", "jpg", "jpeg"], key="xray")
        if file is None:
            st.info("Upload a chest X-ray image to get a prediction and a heatmap of the regions that drove it.")
        else:
            from gradcam import make_gradcam, overlay
            rgb = np.array(Image.open(file).convert("RGB").resize(config.IMG_SIZE))
            model = load_model(str(model_path), model_path.stat().st_mtime)
            idx = None if explain_choice == "Predicted class" else class_names.index(explain_choice)
            cam, probs, used = make_gradcam(model, rgb[None].astype("float32"), idx)
            top = int(np.argmax(probs))
            st.markdown(f'<div class="verdict">Prediction<br><b>{class_names[top]}</b> '
                        f'&nbsp;({probs[top]*100:.1f}% confidence)</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            show_img(rgb, "Input image", c1)
            show_img(overlay(rgb, cam, alpha), f"Grad-CAM for {class_names[used]}", c2)
            st.subheader("Class probabilities")
            st.bar_chart(pd.Series({c: float(p) for c, p in zip(class_names, probs)}))
            st.markdown('<p class="note">Research prototype. Not a medical device; a clinician must confirm any finding.</p>',
                        unsafe_allow_html=True)

# ------------------------------------------------------------------ performance
with tab_perf:
    cmp_file = config.REPORT_DIR / "comparison.json"
    if not cmp_file.exists():
        st.info("Train a model to see its test-set results here.")
    else:
        res = json.loads(cmp_file.read_text())
        show_df(pd.DataFrame({k: {m: v for m, v in d.items() if m != "per_class_recall"}
                              for k, d in res.items()}).T.round(4))
        st.subheader("Per-class recall")
        st.bar_chart(pd.DataFrame({k: d["per_class_recall"] for k, d in res.items()}))
        cols = st.columns(len(res))
        for col, k in zip(cols, res):
            png = config.REPORT_DIR / f"{k}_confusion.png"
            if png.exists():
                show_img(str(png), k, col)
