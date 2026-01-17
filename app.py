import streamlit as st
import joblib
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download once (Streamlit-safe)
nltk.download('stopwords')
nltk.download('wordnet')

# Load saved artifacts
tfidf = joblib.load("tfidf_vectorizer.joblib")
lr_model = joblib.load("best_lr_model.joblib")
rf_model = joblib.load("best_rf_model.joblib")

STOPWORDS = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [lemmatizer.lemmatize(w) for w in text.split() if w not in STOPWORDS]
    return " ".join(tokens)

# Streamlit UI
st.set_page_config(page_title="Sentiment Ranking App", layout="centered")

st.title("⭐ Sentiment Ranking (1–5 Stars)")
st.markdown("Predicts the **review rating** based on review text.")

model_choice = st.selectbox(
    "Choose Model",
    ["Logistic Regression", "Random Forest"]
)

review = st.text_area(
    "Enter review text:",
    height=150,
    placeholder="Type a product review here..."
)

if st.button("Predict Sentiment"):
    if review.strip() == "":
        st.warning("Please enter some text.")
    else:
        model = lr_model if model_choice == "Logistic Regression" else rf_model
        cleaned = clean_text(review)
        vec = tfidf.transform([cleaned])
        pred = model.predict(vec)[0]
        probs = model.predict_proba(vec)[0]

        st.success(f"Predicted Rating: ⭐ {pred}")

        st.subheader("Prediction Confidence")
        st.bar_chart(
            {
                "1 Star": probs[0],
                "2 Stars": probs[1],
                "3 Stars": probs[2],
                "4 Stars": probs[3],
                "5 Stars": probs[4],
            }
        )
