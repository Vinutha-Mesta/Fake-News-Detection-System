"""
train_model.py
--------------
Run this script ONCE to train the fake news detection model.
Works with Fake.csv and True.csv from Kaggle.

Usage:
    python train_model.py
"""

import os
import re
import pickle
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

nltk.download('stopwords', quiet=True)

# ─── CONFIG ───────────────────────────────────────────────────
FAKE_PATH = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'Fake.csv')
TRUE_PATH  = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'True.csv')
MODEL_DIR  = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)
# ──────────────────────────────────────────────────────────────

def preprocess_text(text):
    ps = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [ps.stem(w) for w in tokens if w not in stop_words]
    return ' '.join(tokens)

def main():
    print("=" * 60)
    print("  FAKE NEWS DETECTION - Model Training")
    print("=" * 60)

    # 1. Load Dataset
    print("\n[1/6] Loading Fake.csv and True.csv...")

    if not os.path.exists(FAKE_PATH):
        print(f"\n❌  Fake.csv not found at: {FAKE_PATH}")
        return
    if not os.path.exists(TRUE_PATH):
        print(f"\n❌  True.csv not found at: {TRUE_PATH}")
        return

    fake_df = pd.read_csv(FAKE_PATH)
    true_df = pd.read_csv(TRUE_PATH)

    print(f"    Fake articles : {len(fake_df)}")
    print(f"    Real articles : {len(true_df)}")

    # Assign labels
    fake_df['label'] = 0   # Fake = 0
    true_df['label'] = 1   # Real = 1

    # Combine title + text
    fake_df['text'] = fake_df['title'].fillna('') + ' ' + fake_df['text'].fillna('')
    true_df['text'] = true_df['title'].fillna('') + ' ' + true_df['text'].fillna('')

    # Merge and shuffle
    df = pd.concat([fake_df[['text', 'label']], true_df[['text', 'label']]], ignore_index=True)
    df = df.dropna().sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"    Total articles: {len(df)}")
    print(f"    Fake (0): {(df['label']==0).sum()} | Real (1): {(df['label']==1).sum()}")

    # 2. Preprocess
    print("\n[2/6] Preprocessing text (takes 1-2 minutes)...")
    df['cleaned'] = df['text'].apply(preprocess_text)
    print("    Done.")

    # 3. TF-IDF Feature Extraction
    print("\n[3/6] Extracting TF-IDF features...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df['cleaned'])
    y = df['label']
    print(f"    Feature matrix: {X.shape}")

    # 4. Train/Test Split
    print("\n[4/6] Splitting dataset (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"    Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # 5. Train Model
    print("\n[5/6] Training Logistic Regression...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    print("    Done.")

    # 6. Evaluate
    print("\n[6/6] Evaluating...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n    ✅  Accuracy: {acc * 100:.2f}%")
    print("\n" + classification_report(y_test, y_pred, target_names=['Fake', 'Real']))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'confusion_matrix.png'))
    print("    Confusion matrix saved → models/confusion_matrix.png")

    # Save model & vectorizer
    with open(os.path.join(MODEL_DIR, 'model.pkl'), 'wb') as f:
        pickle.dump(model, f)
    with open(os.path.join(MODEL_DIR, 'vectorizer.pkl'), 'wb') as f:
        pickle.dump(vectorizer, f)

    print("    Model saved      → models/model.pkl")
    print("    Vectorizer saved → models/vectorizer.pkl")
    print("\n" + "=" * 60)
    print("  Done! Now run: python app.py")
    print("=" * 60 + "\n")

if __name__ == '__main__':
    main()