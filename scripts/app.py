import streamlit as st
import joblib
import re
from pathlib import Path


# -------------------------------
# Custom Styling
# -------------------------------
st.set_page_config(page_title="Spam Classifier", page_icon="📩", layout="centered")

st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg, #667eea, #764ba2);
}

/* Main container */
.block-container {
    background-color: white;
    padding: 2rem 3rem 3rem 3rem;
    border-radius: 20px;
    box-shadow: 0px 10px 30px rgba(0,0,0,0.2);
}

/* Title */
h1 {
    text-align: center;
    color: #4a4a4a;
    font-weight: 700;
}

/* Text area */
textarea {
    border-radius: 12px !important;
    border: 1px solid #ccc !important;
    padding: 10px !important;
}

/* Button */
.stButton>button {
    background-color: #667eea;
    color: white;
    border-radius: 12px;
    height: 3em;
    width: 100%;
    font-weight: 600;
    border: none;
    transition: 0.3s;
}

.stButton>button:hover {
    background-color: #5a67d8;
    transform: scale(1.02);
}

/* Success message */
.stSuccess {
    border-radius: 12px;
}

/* Error message */
.stError {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# Load trained model and vectorizer
# -------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "spam_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "vectorizer.pkl"

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# -------------------------------
# Text preprocessing
# -------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '<url>', text)  # replace URLs
    text = re.sub(r'\d+', '<num>', text)             # replace numbers
    text = ''.join([c for c in text if c.isalnum() or c in [' ', '<', '>']])
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# -------------------------------
# Prediction function
# -------------------------------
def predict_message(msg):
    clean_msg = clean_text(msg)
    vect_msg = vectorizer.transform([clean_msg])
    pred = model.predict(vect_msg)[0]
    return pred

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("SMS Spam Classifier")
st.write("Enter a message below and find out if it is spam or ham.")

user_input = st.text_area("Type your message here:")

if st.button("Check Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message!")
    else:
        prediction = predict_message(user_input)
        if prediction == "spam":
            st.error("⚠️ This message is SPAM!")
        else:
            st.success("✅ This message is HAM!")
