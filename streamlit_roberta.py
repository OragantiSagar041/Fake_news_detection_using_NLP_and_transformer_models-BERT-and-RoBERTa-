import streamlit as st
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification

# ✅ First Streamlit command
st.set_page_config(page_title="Fake News Detector", layout="wide")

# -------------------------
# Load Model & Tokenizer
# -------------------------
MODEL_PATH = r"C:\Users\sagar\Downloads\kavi_project\fake_news_detection_bert\fake_32\model"
tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
model = RobertaForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

# -------------------------
# Prediction Function
# -------------------------
def predict_text(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, axis=1).item()
    return "REAL" if pred == 1 else "FAKE"

# -------------------------
# Streamlit UI
# -------------------------
st.title("📰 Fake News Detector (RoBERTa)")
st.write("Enter a news headline or article to check if it's **REAL or FAKE**.")

user_input = st.text_area("Paste news text here:", "")

if st.button("Check"):
    if user_input.strip() != "":
        prediction = predict_text(user_input)
        st.subheader(f"Prediction: {prediction}")
    else:
        st.warning("⚠️ Please enter some text before testing.")
