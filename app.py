import streamlit as st
import pickle
import re

# Load model
with open("spam_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load TF-IDF
with open("tfidf_vectorizer.pkl", "rb") as file:
    tfidf = pickle.load(file)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text.strip()

st.title("📩 Email Spam Detection")
st.write("Check whether your message is Spam or Ham.")

message = st.text_area("Enter your message:")

if st.button("Check Message"):
    if message.strip():
        cleaned = clean_text(message)
        vector = tfidf.transform([cleaned])
        prediction = model.predict(vector)[0]

        if prediction == "spam":
            st.error("⚠️ This message is SPAM!")
        else:
            st.success("✅ This message is NOT SPAM!")
    else:
        st.warning("Please enter a message.")
