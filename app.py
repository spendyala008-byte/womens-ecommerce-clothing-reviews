import json
import re
from pathlib import Path
import hashlib

import streamlit as st
import torch
from torch import nn
import nltk
from nltk.tokenize import word_tokenize

@st.cache_resource
def setup_nltk():
    nltk.download("punkt_tab", quiet=True, raise_on_error=True)
    return True

setup_nltk()

ROOT = Path(__file__).resolve().parent
MAX_LEN = 100


def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=100, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        lengths = (x != 0).sum(dim=1).clamp(min=1).cpu()
        embedded = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        return self.fc(self.dropout(hidden[-1])).squeeze(1)


@st.cache_resource
def load_assets(model_modified_time):
    with (ROOT / 'vocab.json').open(encoding='utf-8') as f:
        vocab = json.load(f)
    model = SentimentLSTM(len(vocab))
    state = torch.load(ROOT / 'lstm_model.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, vocab


st.set_page_config(page_title='Clothing Review Predictor', page_icon='🛍️')
st.title('🛍️ Customer Review Recommendation Predictor')
st.write('PyTorch LSTM model trained on clothing reviews. Enter a review to predict whether the customer would recommend the product.')

if not (ROOT / 'lstm_model.pth').exists() or not (ROOT / 'vocab.json').exists():
    st.warning('Model files missing: export lstm_model.pth and vocab.json from your trained notebook and place them beside app.py.')
    st.stop()
model_path = ROOT / "lstm_model.pth"
try:
    model, vocab = load_assets(model_path.stat().st_mtime)
except Exception as exc:
    st.error(f'Unable to load model: {exc}. Check that the vocabulary and model architecture match training.')
    st.stop()


st.write(
    "Streamlit Model SHA256:",
    hashlib.sha256(model_path.read_bytes()).hexdigest()
)

review = st.text_area('Customer review', placeholder='The fabric is comfortable and fits perfectly.', height=130)
if st.button('Predict recommendation', type='primary'):
    cleaned = clean_text(review)
    if not cleaned:
        st.error('Please enter a review containing words.')
    else:
        tokens = word_tokenize(cleaned)

        ids = [vocab.get(word, 1)for word in tokens[:MAX_LEN]]

        ids += [0] * (MAX_LEN - len(ids))

        with torch.inference_mode():

            logit = model(torch.tensor([ids], dtype=torch.long))

        probability = torch.sigmoid(logit).item()

        threshold = 0.65

        label = (
            "Recommended ✅"if probability >= threshold else "Not Recommended ❌" )

        st.subheader(label)

        st.metric("Estimated recommendation probability",f"{probability:.1%}")

        st.caption("This is a model estimate, not a verified customer intention.")
