"""Web demo: streamlit run app.py"""
from pathlib import Path

import streamlit as st
from PIL import Image

from common import get_device, load_checkpoint
from predict import predict

st.title("Chest X-Ray Classifier")
st.warning("Educational project only. Not for medical diagnosis.")

if not Path("model.pt").exists():
    st.error("model.pt not found. Run train.py first.")
    st.stop()


@st.cache_resource
def load():
    device = get_device()
    return (*load_checkpoint("model.pt", device), device)


file = st.file_uploader("Upload a chest X-ray", type=["png", "jpg", "jpeg"])
if file:
    model, classes, device = load()
    image = Image.open(file)
    scores, overlay = predict(model, classes, image, device)
    left, right = st.columns(2)
    left.image(image, caption="Input")
    right.image(overlay, caption="Grad-CAM: regions that influenced the result")
    for name, score in scores.items():
        st.progress(score, text=f"{name}: {score:.1%}")
