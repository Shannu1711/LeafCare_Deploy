"""LeafCare Streamlit interface for models trained by models/train_model.py."""
import hashlib
import html
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from matplotlib import colormaps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.transfer_learning import preprocess_pixels, gradcam

st.set_page_config(page_title="LeafCare | Plant health scanner", page_icon="🌿", layout="wide")
st.markdown("""
<style>
.stApp {background:#f4f8f3;color:#17382b}
[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1220px;padding-top:2.4rem}
.hero{background:linear-gradient(115deg,#164734,#357b4f);color:#fff;padding:2.2rem;border-radius:24px;box-shadow:0 12px 34px #173b2320}
.hero h1{color:white;font-size:clamp(2rem,4vw,3.2rem);margin:0 0 .45rem;font-weight:800}
.hero p{color:#e7f6e9;margin:0;max-width:650px}
.kicker{font-size:12px;letter-spacing:.15em;font-weight:700;color:#bbebc1;margin-bottom:.5rem}
[data-testid="stMetric"]{background:#fff;border:1px solid #dce8db;padding:1rem;border-radius:14px}
[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border-radius:18px}
.stButton button{background:#26734d;color:white;border:0;border-radius:12px;min-height:3rem;font-weight:700}
.stButton button:hover{background:#195c38;color:white}
[data-testid="stFileUploader"]{background:#f0f7ef;padding:.7rem;border:1px dashed #a0c7a7;border-radius:14px}
.card{background:#edf7ed;padding:1rem;border:1px solid #d7ebd8;border-radius:14px}
.card b{color:#205638}
.note{font-size:.88rem;color:#41634d}
@media(prefers-color-scheme:dark){.stApp{background:#f4f8f3;color:#17382b}}
</style>
""", unsafe_allow_html=True)

st.markdown("""<section class="hero"><div class="kicker">LEAFCARE · AI PLANT HEALTH</div><h1>Grow healthier. Detect earlier.</h1><p>Upload a clear leaf photograph to identify possible disease, see model confidence and explore which image regions influenced the prediction.</p></section>""", unsafe_allow_html=True)

def display(label):
    # PlantVillage Kaggle folder names may use one or more underscores.
    return " ".join(label.replace("_", " ").split())

def recommendation(label):
    words = display(label).lower()
    if "healthy" in words:
        return "Continue normal plant care and monitor for new spots, discoloration or wilting."
    for term, suggestion in [
        ("late blight", "Isolate suspected affected plants and seek prompt confirmation from a local agricultural extension officer. Avoid moving infected foliage."),
        ("early blight", "Check lower leaves for lesions. Remove infected debris where practical, rotate crops, and water near the soil."),
        ("bacterial spot", "Avoid overhead watering, use clean tools, and avoid handling plants while wet. Ask an extension officer about locally approved management."),
        ("leaf mold", "Improve ventilation and reduce prolonged humidity around foliage."),
        ("septoria", "Remove badly affected lower leaves where practical and improve spacing and airflow."),
        ("spider mites", "Inspect leaf undersides for mites and fine webbing. Isolate heavily affected plants and seek advice on appropriate controls."),
        ("target spot", "Clear infected debris, improve airflow and limit prolonged leaf wetness."),
        ("yellowleaf", "Inspect plants for whiteflies and seek expert confirmation of the possible viral disease."),
        ("yellow leaf", "Inspect plants for whiteflies and seek expert confirmation of the possible viral disease."),
        ("mosaic virus", "Disinfect tools and avoid handling healthy plants after suspected infected plants. Seek expert confirmation."),
    ]:
        if term in words:
            return suggestion
    return "Monitor symptoms, use clean tools and obtain local agricultural advice before selecting treatment."

def available_models():
    root = ROOT / "models" / "trained"
    found = {}
    for folder in sorted(root.glob("*")):
        if (folder / "model.keras").is_file() and (folder / "model_metadata.json").is_file():
            try:
                meta = json.loads((folder / "model_metadata.json").read_text(encoding="utf-8"))
                found[folder.name] = (folder, meta)
            except (OSError, ValueError):
                pass
    return found

@st.cache_resource(show_spinner=False)
def load_model(path, modified):
    return tf.keras.models.load_model(path, compile=False)

models = available_models()
with st.sidebar:
    st.header("🌿 LeafCare")
    st.caption("Plant disease detection")
    threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.50, .05)
    if models:
        options = sorted(models, key=lambda k: models[k][1].get("validation_accuracy", 0), reverse=True)
        chosen = st.selectbox("Trained model", options, format_func=lambda x: x.replace("_"," ").upper())
        folder, meta = models[chosen]
        st.caption("Models are ordered by validation accuracy.")
    st.divider()
    st.caption("For educational use. A prediction is a screening result and requires confirmation.")

if not models:
    st.warning("No trained model is available yet. Run the preprocessing and training commands in README.md. This page will enable prediction after a model and its class metadata are saved.")
    st.stop()

a,b,c = st.columns(3)
a.metric("Supported classes", len(meta["class_names"]))
b.metric("Held-out test accuracy", f"{meta['test_accuracy']:.1%}")
c.metric("Macro F1-score", f"{meta['macro_f1']:.3f}")
st.caption("Metrics shown above are from the saved model’s independent dataset test split.")

left,right = st.columns([1,1], gap="large")
with left:
    st.subheader("Scan a leaf")
    with st.container(border=True):
        upload = st.file_uploader("Choose a leaf photograph", type=["jpg","jpeg","png"], help="Use one in-focus leaf in good lighting.")
        if not upload:
            st.session_state.pop("result", None)
            st.info("Upload a leaf to begin.")
            st.stop()
        raw = upload.getvalue()
        try:
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
            image.thumbnail((1400,1400))
        except (OSError, ValueError):
            st.error("This image could not be opened.")
            st.stop()
        st.image(image, caption="Uploaded leaf", use_container_width=True)
        file = folder / "model.keras"
        key = (hashlib.sha256(raw).hexdigest(), str(file), file.stat().st_mtime_ns)
        if st.session_state.get("result", {}).get("key") != key:
            st.session_state.pop("result", None)
        if st.button("Analyse leaf", type="primary", use_container_width=True):
            try:
                with st.spinner("Analysing leaf…"):
                    model = load_model(str(file), key[-1])
                    size = int(meta["image_size"])
                    rgb = np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB").resize((size,size),Image.Resampling.LANCZOS), dtype=np.float32)
                    batch = np.expand_dims(preprocess_pixels(rgb.copy(), meta["model_type"]), 0)
                    started = time.perf_counter()
                    scores = model(batch, training=False).numpy()[0]
                    elapsed = time.perf_counter()-started
                    if len(scores) != len(meta["class_names"]) or not np.isfinite(scores).all():
                        raise ValueError("Model output does not match saved classes")
                    index = int(np.argmax(scores))
                    result = {"key":key,"scores":scores.tolist(),"index":index,"seconds":elapsed}
                    try:
                        heat = gradcam(model, batch, index)
                        if float(heat.max()) <= 0:
                            raise ValueError("No positive class activation in this image")
                        heat_img = Image.fromarray(np.uint8(heat*255)).resize(image.size, Image.Resampling.BILINEAR)
                        heat_rgb = (colormaps["turbo"](np.asarray(heat_img)/255)[...,:3]*255).astype(np.uint8)
                        overlay = Image.blend(image, Image.fromarray(heat_rgb), .42)
                        buffer = io.BytesIO()
                        overlay.save(buffer, format="PNG")
                        result["heatmap"] = buffer.getvalue()
                    except Exception as exc:
                        result["heatmap_error"] = str(exc)
                    st.session_state["result"] = result
            except Exception as exc:
                st.session_state.pop("result", None)
                st.error(f"Could not complete prediction: {exc}")

with right:
    st.subheader("Diagnosis report")
    result = st.session_state.get("result")
    if not result:
        st.info("Your report will appear after you analyse the image.")
    else:
        labels = meta["class_names"]
        label = labels[result["index"]]
        confidence = float(result["scores"][result["index"]])
        with st.container(border=True):
            st.caption("Predicted class")
            st.header(display(label))
            st.metric("Model confidence", f"{confidence:.1%}")
            st.progress(float(np.clip(confidence,0,1)))
            st.caption(f"Model inference time · {result['seconds']*1000:.0f} ms")
            if confidence < threshold:
                st.warning("Low confidence. Try a clearer image and seek expert confirmation.")
            elif "healthy" in label.lower():
                st.success("Healthy class predicted.")
            else:
                st.warning("Possible disease detected. Confirm before treatment.")
        st.markdown("#### Care guidance")
        st.markdown(f'<div class="card">{html.escape(recommendation(label))}</div>', unsafe_allow_html=True)
        st.markdown("#### Top predictions")
        for i in np.argsort(result["scores"])[::-1][:5]:
            probability = float(result["scores"][i])
            st.progress(float(np.clip(probability,0,1)), text=f"{display(labels[i])} · {probability:.1%}")
        if "heatmap" in result:
            st.markdown("#### Grad-CAM model attention")
            st.image(result["heatmap"], use_container_width=True)
            st.caption("Warmer colors indicate greater positive influence on the predicted class. This is model attention, not a verified lesion segmentation.")
            st.download_button("Download Grad-CAM image", result["heatmap"], "leafcare_gradcam.png", "image/png")
        else:
            st.info("Grad-CAM unavailable for this image: " + result.get("heatmap_error","unknown reason"))
        report = {"model":chosen, "predicted_class":label, "confidence":confidence, "inference_seconds":result["seconds"], "guidance":recommendation(label)}
        st.download_button("Download prediction report", json.dumps(report, indent=2), "leafcare_prediction.json", "application/json")
st.divider()
st.caption("LeafCare · Streamlit + TensorFlow · Image classification only. Confirm diagnoses with an agricultural expert before treatment.")
