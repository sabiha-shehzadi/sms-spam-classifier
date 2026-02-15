import tkinter as tk
from tkinter import messagebox
import joblib
import string
import re

# -------------------------------
# Load the trained model and vectorizer
# -------------------------------
model = joblib.load('spam_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# -------------------------------
# Preprocessing function
# -------------------------------
def clean_text(text):
    text = str(text).lower()
    # Replace URLs with a token
    text = re.sub(r'http\S+|www\S+', '<url>', text)
    # Replace numbers with a token
    text = re.sub(r'\d+', '<num>', text)
    # Remove unnecessary punctuation (keep letters and space)
    text = ''.join([c for c in text if c.isalnum() or c in [' ', '<', '>']])
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# -------------------------------
# Predict function
# -------------------------------
def predict_message(msg):
    clean_msg = clean_text(msg)
    vect_msg = vectorizer.transform([clean_msg])
    pred = model.predict(vect_msg)[0]
    return pred

# -------------------------------
# GUI setup
# -------------------------------
def check_message():
    msg = entry.get()
    if msg.strip() == "":
        messagebox.showwarning("Input Error", "Please enter a message!")
        return
    pred = predict_message(msg)
    messagebox.showinfo("Prediction", f"Message is: {pred}")

root = tk.Tk()
root.title("SMS Spam Classifier")
root.geometry("400x150")  # optional: set window size

entry = tk.Entry(root, width=50)
entry.pack(padx=20, pady=20)

btn = tk.Button(root, text="Check Message", command=check_message)
btn.pack(pady=10)

root.mainloop()
