from flask import Flask, request, jsonify, send_from_directory
import pickle
import re
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Preprocessing (same as training)
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# Serve frontend
@app.route('/')
def home():
    return send_from_directory('.', 'index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['text']

    if len(data.split()) == 1:
        data = "i feel " + data

    cleaned = preprocess(data)
    vect = vectorizer.transform([cleaned])
    pred = model.predict(vect)

    return jsonify({'emotion': pred[0]})

if __name__ == "__main__":
    app.run(debug=True)