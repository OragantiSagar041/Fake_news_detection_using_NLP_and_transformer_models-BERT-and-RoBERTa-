import streamlit as st
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel

# -----------------------------
# Define Model Class (must match training)
# -----------------------------
class FakeNewsClassifier(nn.Module):
    def __init__(self, hidden_size=512):
        super(FakeNewsClassifier, self).__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        self.fc1 = nn.Linear(768, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, 2)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        x = self.fc1(pooled_output)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# -----------------------------
# Load Model and Tokenizer
# -----------------------------
@st.cache_resource
def load_model_and_tokenizer():
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    model = FakeNewsClassifier(hidden_size=512)
    # Load weights from .pt file
    model.load_state_dict(torch.load(
        r"C:\Users\sagar\Downloads\kavi_project\fake_news_detection_bert\fake_32\c2_new_model_weights.pt",
        map_location=torch.device("cpu")
    ))
    model.eval()
    return model, tokenizer

model, tokenizer = load_model_and_tokenizer()
MAX_LENGTH = 128

# -----------------------------
# Prediction Function
# -----------------------------
def predict_news(text):
    tokens = tokenizer.encode_plus(
        text,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )
    input_ids = tokens["input_ids"]
    attention_mask = tokens["attention_mask"]

    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        prediction = torch.argmax(logits, dim=1).item()

    return "🟢 Real News" if prediction == 0 else "🔴 Fake News"

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Fake News Detection", layout="centered")
st.title("📰 Fake News Detection with BERT")
st.markdown("Enter a news headline or short article below to classify it as **Real** or **Fake**.")

user_input = st.text_area("✍️ Enter News Text:", height=150)

if st.button("🔍 Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some news text.")
    else:
        result = predict_news(user_input)
        st.success(f"Prediction: **{result}**")
