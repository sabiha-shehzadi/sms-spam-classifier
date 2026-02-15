# spam_classifier.py
import pandas as pd
import string
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# -------------------------------
# 1. Load Dataset safely
# -------------------------------
data_path = os.path.join('data', 'smsspam.csv')

if not os.path.isfile(data_path):
    raise FileNotFoundError(f"Dataset not found at {data_path}. Please check the path!")

# Manually select first 2 columns (label and message)
df = pd.read_csv(data_path, sep=',', header=None, encoding='latin-1', usecols=[0, 1])
df.columns = ['label', 'message']

print("Dataset preview:")
print(df.head())
print(df.info())

# -------------------------------
# 2. Robust Text Preprocessing
# -------------------------------
def clean_text(text):
    text = str(text).lower()  # lowercase
    text = re.sub(r'http\S+|www\S+', '', text)  # remove URLs
    text = re.sub(r'\d+', '', text)             # remove numbers
    text = text.translate(str.maketrans('', '', string.punctuation))  # remove punctuation
    text = text.encode('ascii', 'ignore').decode('ascii')  # remove emojis
    text = re.sub(r'\s+', ' ', text).strip()  # remove extra spaces
    return text

# Drop missing messages or labels
df = df.dropna(subset=['message', 'label'])
df['message'] = df['message'].astype(str)
df['label'] = df['label'].astype(str).str.strip().str.lower()
df = df[df['label'].isin(['spam', 'ham'])]  # keep only spam/ham labels

df['clean_message'] = df['message'].apply(clean_text)

print("Text preprocessing done. Preview:")
print(df[['label', 'message', 'clean_message']].head())

# -------------------------------
# 3. Split Dataset
# -------------------------------
X = df['clean_message']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Data split. Training size:", len(X_train), "Testing size:", len(X_test))

# -------------------------------
# 4. Vectorize Text (TF-IDF)
# -------------------------------
vectorizer = TfidfVectorizer()
X_train_vect = vectorizer.fit_transform(X_train)
X_test_vect = vectorizer.transform(X_test)
print("Vectorization complete. Number of features:", X_train_vect.shape[1])

# -------------------------------
# 5. Train Model
# -------------------------------
model = MultinomialNB()
model.fit(X_train_vect, y_train)
print("Model training complete.")

# -------------------------------
# 6. Evaluate Model
# -------------------------------
y_pred = model.predict(X_test_vect)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))

# -------------------------------
# 7. Test New Messages
# -------------------------------
test_messages = [
    "Congratulations! You won a free ticket!",
    "Hey, are we meeting today?",
    "Win 1000$ now! Visit www.example.com",
    "Congrats 🎉 you got selected!"
]

test_messages_clean = [clean_text(msg) for msg in test_messages]
test_vect = vectorizer.transform(test_messages_clean)
predictions = model.predict(test_vect)

for msg, pred in zip(test_messages, predictions):
    print(f"Message: '{msg}' → Prediction: {pred}")

# -------------------------------
# 8. Save Model & Vectorizer
# -------------------------------
joblib.dump(model, 'spam_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
print("Model and vectorizer saved successfully!")
