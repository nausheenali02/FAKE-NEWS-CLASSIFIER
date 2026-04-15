import os

# --- 1. MAC & VERSION STABILITY FIXES ---
os.environ['KMP_DUPLICATE_LIB_OK']='True'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' # Force CPU for Mac stability
os.environ['TF_USE_LEGACY_KERAS'] = '1'    # Tells TF to use Keras 2 logic

import numpy as np
import tensorflow as tf
import tf_keras as keras  # This is the secret to loading Keras 2 models in 2026
from flask import Flask, request, jsonify, render_template
from tf_keras.preprocessing.sequence import pad_sequences
from tf_keras.preprocessing.text import one_hot
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Force CPU usage for Apple Silicon
tf.config.set_visible_devices([], 'GPU')

# Initialize Flask
app = Flask(__name__)

# --- 2. CONFIGURATION ---
VOC_SIZE = 5000
SENT_LENGTH = 300
MODEL_PATH = 'fake_news_detector_91.h5'
ps = PorterStemmer()

# Ensure NLTK data is present
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# --- 3. LOAD MODEL GLOBALLY ---
model = None
try:
    # Using the tf_keras loader bypasses the "unexpected keyword" errors
    model = keras.models.load_model(MODEL_PATH)
    if model:
        print("✅ SUCCESS: Model loaded successfully using Legacy Bridge!")
except Exception as e:
    print(f"❌ CRITICAL ERROR: {e}")

# --- 4. PREPROCESSING ---
def preprocess(content):
    review = re.sub('[^a-zA-Z]', ' ', content)
    review = review.lower()
    review = review.split()
    review = [ps.stem(word) for word in review if not word in stopwords.words('english')]
    review = ' '.join(review)
    return review

# --- 5. ROUTES ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global model
    try:
        if model is None:
            return jsonify({'result': 'Error', 'confidence': 0, 'message': 'Model not loaded.'})

        data = request.get_json()
        raw_text = data.get('news', '')

        if not raw_text or len(raw_text.strip()) < 10:
            return jsonify({'result': 'Error', 'confidence': 0, 'message': 'Text too short.'})

        # Process
        cleaned = preprocess(raw_text)
        
        # Important: Use the same tokenizer logic as training
        onehot_repr = [one_hot(cleaned, VOC_SIZE)]
        padded = pad_sequences(onehot_repr, padding='pre', maxlen=SENT_LENGTH)
        
        # Predict
        prediction = model.predict(np.array(padded))
        prob = float(prediction[0][0])
        
        # Output Logic
        if prob > 0.5:
            label = "REAL"
            confidence = round(prob * 100, 2)
        else:
            label = "FAKE"
            confidence = round((1 - prob) * 100, 2)

        return jsonify({'result': label, 'confidence': confidence})

    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({'result': 'Error', 'confidence': 0, 'message': str(e)})

if __name__ == '__main__':
    print("Starting Flask Server on http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=True)