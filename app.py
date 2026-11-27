
import streamlit as st
import joblib
import re
from bs4 import BeautifulSoup

# 1. Configure the web application
st.set_page_config(
    page_title="IMDb Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

# 2. Load our trained machine learning model
@st.cache_resource
def load_model():
    return joblib.load("sentiment_model.joblib")

model = load_model()

# 3. Preprocess the user's movie review
def preprocess_text(text):
    text = BeautifulSoup(text, "html.parser").get_text()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# 4. Display the application title
st.title("🎬 IMDb Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review below to predict whether "
    "the sentiment is positive or negative."
)

# 5. Get review from the user
review = st.text_area(
    "Enter your movie review:",
    placeholder="Example: This movie was absolutely fantastic!",
    height=180
)

# 6. Predict sentiment when the button is clicked
if st.button("Analyse Sentiment"):

    if not review.strip():
        st.warning("Please enter a movie review.")

    else:
        cleaned_review = preprocess_text(review)

        prediction = model.predict([cleaned_review])[0]

        st.subheader("Prediction Result")

        if prediction == "pos":
            st.success("😊 Positive Review")

        else:
            st.error("😞 Negative Review")
