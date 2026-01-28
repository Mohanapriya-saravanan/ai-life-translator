import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
data = pd.read_csv("data/sample_messages.csv")

# Train model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data["message"])
y = data["label"]

model = MultinomialNB()
model.fit(X, y)

# UI
st.set_page_config(page_title="AI Life Translator", page_icon="🧠")
st.title("🧠 AI Life Translator")
st.write("Understand digital messages and detect scam or risky communication")

user_input = st.text_area("Paste any message you received:")

if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter a message")
    else:
        vector = vectorizer.transform([user_input])
        prediction = model.predict(vector)[0]

        if prediction == "safe":
            st.success("✅ This message looks SAFE")
        elif prediction == "risky":
            st.warning("⚠️ This message looks RISKY")
        else:
            st.error("🚨 This message looks like a SCAM")
