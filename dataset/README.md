# 📰 Fake News Detection System

A complete ML + NLP project that classifies news articles as **Real** or **Fake**,
with a Flask REST API backend and a clean HTML/CSS/JS frontend.

---

## 📁 Folder Structure

```
fake_news_detection/
│
├── backend/
│   ├── app.py              ← Flask REST API server
│   ├── train_model.py      ← Model training script (run once)
│   └── requirements.txt    ← Python dependencies
│
├── frontend/
│   └── index.html          ← Standalone HTML UI (no build step)
│
├── dataset/
│   └── news.csv            ← Place your Kaggle dataset here
│
├── models/                 ← Auto-created after training
│   ├── model.pkl
│   ├── vectorizer.pkl
│   └── confusion_matrix.png
│
├── notebooks/
│   └── analysis.ipynb      ← EDA + multi-model comparison notebook
│
└── README.md
```

---

## ⚙️ Setup Instructions

### Step 1 – Install Python dependencies

```bash
cd backend
pip install -r requirements.txt
```

### Step 2 – Download the dataset

1. Go to: https://www.kaggle.com/c/fake-news/data
2. Download `train.csv`
3. Rename it to `news.csv`
4. Place it in the `dataset/` folder

   The CSV must have at least:
   - `text` column – news article content
   - `label` column – `0` = Fake, `1` = Real

   *(If it has `title` + `text` separately, the script will combine them automatically.)*

### Step 3 – Train the model

```bash
cd backend
python train_model.py
```

This will:
- Preprocess the text (clean, stem, remove stopwords)
- Extract TF-IDF features (5,000 bigrams)
- Train a Logistic Regression classifier
- Print accuracy + classification report
- Save `model.pkl` and `vectorizer.pkl` to `models/`

### Step 4 – Start the Flask server

```bash
cd backend
python app.py
```

Server runs at: `http://127.0.0.1:5000`

### Step 5 – Open the frontend

Simply open `frontend/index.html` in any browser.
No build tools or npm required.

---

## 🔌 API Reference

### `POST /predict`

Classify a news article.

**Request body (JSON):**
```json
{ "text": "Your news article text here..." }
```

**Response (JSON):**
```json
{
  "prediction": "Real News",
  "label": 1,
  "confidence": 94.23,
  "real_probability": 94.23,
  "fake_probability": 5.77
}
```

### `GET /status`

Check if the server and model are ready.

```json
{ "model_loaded": true, "status": "ready" }
```

---

## 📊 Tech Stack

| Layer       | Technology                      |
|-------------|----------------------------------|
| Language    | Python 3.10+                     |
| ML Model    | Logistic Regression (scikit-learn)|
| NLP         | NLTK – Stemming, Stopwords       |
| Features    | TF-IDF (5,000 bigrams)           |
| Backend     | Flask + Flask-CORS               |
| Frontend    | Vanilla HTML / CSS / JS          |
| Notebook    | Jupyter Notebook                 |

---

## 🧪 Model Performance (typical on Kaggle dataset)

| Model                | Accuracy |
|----------------------|----------|
| Naive Bayes          | ~93%     |
| Logistic Regression  | ~98%     |
| SVM (Linear)         | ~98%     |
| Random Forest        | ~96%     |

---

## 🚀 Future Enhancements

- BERT / LSTM deep-learning models
- Real-time browser extension
- Multilingual detection
- Social media API integration

---

## 📄 License

MIT – Free to use for academic and personal projects.
