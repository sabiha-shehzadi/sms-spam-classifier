# 📩 SMS Spam Classifier

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-success)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A **Machine Learning-based SMS Spam Detection System** built with Python and Streamlit.  
This project classifies SMS messages as **Spam** or **Ham** in real-time, using a trained ML model and clean text preprocessing.

---

## 🔥 Features

- Real-time spam detection with an interactive **Streamlit UI**  
- Text preprocessing:
  - Convert text to lowercase  
  - Replace URLs with `<url>`  
  - Replace numbers with `<num>`  
  - Remove special characters  
- **TF-IDF Vectorization** for feature extraction  
- Supports multiple models: Naive Bayes, Logistic Regression, Linear SVM  
- Clean, modern UI with rounded buttons and alerts  

---

## 📁 Project Structure
```
sms-spam-classifier/
├─ data/ # Original CSV data (smsspam.csv)
├─ models/ # Saved models & vectorizers (.pkl files)
├─ scripts/ # Python scripts
│ ├─ app.py # Streamlit app
│ ├─ spam_classifier.py # Model training script
│ ├─ predict.py # Prediction helper
│ └─ foldercreation_script.py # Folder setup utility
├─ images/ # Screenshots / demo GIFs
├─ requirements.txt # Python dependencies
└─ README.md
```
---

## 🛠️ Technologies Used

- **Python 3.10+**  
- **Streamlit** for interactive UI  
- **Scikit-learn** for ML (Naive Bayes, Logistic Regression, Linear SVM)  
- **Pandas & NumPy** for data handling  
- **Regex** for text preprocessing  

---

## 📊 Model Performance

| Model                  | Accuracy | Precision | Recall | F1-Score |
|------------------------|----------|-----------|--------|----------|
| Multinomial Naive Bayes| 97%      | 0.95      | 0.98   | 0.96     |
| Logistic Regression    | 98%      | 0.97      | 0.98   | 0.975    |
| Linear SVM             | 98%      | 0.97      | 0.98   | 0.975    |

> Metrics based on SMS Spam Collection Dataset (~5,574 messages)

---

## 🎨 Streamlit App Screenshots

**Enter your message and click "Check Message" to classify it:**

![App Screenshot - Ham](images/screenshot1.png)  
*Example of a Ham message*  

![App Screenshot - Spam](images/screenshot2.png)  
*Example of a Spam message*  

> Replace the above images with your actual screenshots from `images/` folder.

---

## 🚀 How to Run Locally

1. **Clone the repo**

```bash
git clone https://github.com/sabiha-shehzadi/sms-spam-classifier.git
cd sms-spam-classifier
```

**Create a virtual environment**

```
python -m venv venv
```

**Activate virtual environment**

```
venv\Scripts\activate
```


**Install dependencies**
```
pip install -r requirements.txt
```

**Run the Streamlit app**
```
streamlit run scripts/app.py
```
