import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download

from model import MultiModalModel
from config import *

# ======================
# LOAD MODEL
# ======================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Download model.pt from Hugging Face Hub if not already present locally
MODEL_REPO = "shreya7689/ecg-report-model"
MODEL_FILENAME = "model.pt"

with st.spinner("Downloading model weights (first run only)..."):
    model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILENAME)

model = MultiModalModel().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

# ======================
# UI
# ======================
st.title("🫀 ECG + Report Diagnosis System")

st.write("Upload ECG image and enter report text")

# IMAGE INPUT
uploaded_file = st.file_uploader("Upload ECG Image", type=["png", "jpg", "jpeg"])

# TEXT INPUT
text_input = st.text_area("Enter Clinical Report")

# ======================
# PREDICT BUTTON
# ======================
if st.button("Predict"):

    if uploaded_file is None or text_input.strip() == "":
        st.warning("Please provide both image and text")
    else:
        # IMAGE
        image = Image.open(uploaded_file).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)

        # TEXT
        encoding = tokenizer(
            text_input,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
        encoding = {k: v.to(device) for k, v in encoding.items()}

        # PREDICTION
        with torch.no_grad():
            output = model(image, encoding)
            probs = torch.softmax(output, dim=1)
            pred = torch.argmax(probs, dim=1).item()

        st.success(f"Predicted Class: {pred}")

        # SHOW CONFIDENCE
        st.write("Confidence Scores:")
        for i, p in enumerate(probs[0]):
            st.write(f"Class {i}: {p.item():.4f}")