import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import time
import torch

# Page setup
st.set_page_config(page_title="Pill Counter", page_icon="💊")
st.title("💊 Pill Counter App")
st.write("Rasm yuklang va tabletkalar sonini aniqlang!")

# Load YOLO model
@st.cache_resource
def load_model():
    model_path = r"D:\\Data Science and AI\\Pill-counter-app\\model\\best.pt"

    try:
        model = YOLO(model_path)
        return model
    except Exception as e:
        st.error(f"Modelni yuklashda xatolik: {e}")
        return None 

model = load_model()

# File uploader
uploaded_file = st.file_uploader("Rasm yuklang", type=["jpg", "jpeg", "png"])

if uploaded_file and model:
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)
    st.image(image, caption="📸 Yuklangan rasm", use_container_width=True)

    with st.spinner("Tabletka sanalmoqda..."):
        time.sleep(1)

        # ✅ Added NMS and GPU support 
        device = "cuda" if torch.cuda.is_available() else "cpu"
        results = model.predict(
            source=image_np,
            conf=0.6,         # confidence threshold
            iou=0.5,          # Non-Max Suppression threshold (lower = fewer overlaps)
            device=device,
            verbose=False
        )

    # ✅ Count detected pills
    pill_count = len(results[0].boxes)
    st.success(f"✅ {pill_count} ta tabletka topildi")

    # Show result image
    result_img = results[0].plot()
    st.image(result_img, caption="Natija", use_container_width=True)

else:
    st.info("Rasm yuklang.")
