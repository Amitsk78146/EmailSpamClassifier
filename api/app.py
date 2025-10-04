from flask import Flask, request, render_template
import joblib
import os
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# --- NLTK Setup ---
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# --- File Path Setup ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Models are in the project root, so go one level up
VECTORIZER_PATH = os.path.join(BASE_DIR, "..", "vectorizer.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "..", "model.pkl")

# --- Model Loading ---
try:
    tfidf = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)
    print("Models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")
    exit()

# --- Flask App ---
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "..", "templates"))

# --- Preprocessing Function ---
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    y = [i for i in text if i.isalnum()]
    y = [i for i in y if i not in stop_words and i not in string.punctuation]
    y = [ps.stem(i) for i in y]
    return " ".join(y)

# --- Routes ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    transformed_message = transform_text(message)
    vector_input = tfidf.transform([transformed_message]).toarray()
    prediction = model.predict(vector_input)[0]
    result = "Spam 🚨" if prediction == 1 else "Not Spam ✅"
    return render_template('index.html', prediction_text=f"The message is: {result}")

# --- Run App ---
if __name__ == "__main__":
    app.run(debug=True)
