from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords', quiet=True)

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'model.pkl')
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'vectorizer.pkl')

model = None
vectorizer = None

def load_model():
    global model, vectorizer
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(VECTORIZER_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
        print("Model and vectorizer loaded successfully.")
    except FileNotFoundError:
        print("Model files not found. Please train the model first by running train_model.py")

def preprocess_text(text):
    ps = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [ps.stem(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or vectorizer is None:
        return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500

    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400

    news_text = data['text']
    if not news_text.strip():
        return jsonify({'error': 'Text is empty'}), 400

    cleaned = preprocess_text(news_text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    proba = model.predict_proba(vectorized)[0]

    result = {
        'prediction': 'Real News' if prediction == 1 else 'Fake News',
        'label': int(prediction),
        'confidence': round(float(max(proba)) * 100, 2),
        'fake_probability': round(float(proba[0]) * 100, 2),
        'real_probability': round(float(proba[1]) * 100, 2),
    }
    return jsonify(result)

@app.route('/status', methods=['GET'])
def status():
    return jsonify({
        'model_loaded': model is not None,
        'status': 'ready' if model is not None else 'model_not_trained'
    })

if __name__ == '__main__':
    load_model()
    app.run(debug=True, port=5001)
