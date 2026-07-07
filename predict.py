import joblib
from preprocess import clean_text

# Load model and vectorizer
model = joblib.load("../model.pkl")
vectorizer = joblib.load("../vectorizer.pkl")

# Get user input
text = input("Enter message: ")

# Preprocess text
clean = clean_text(text)

# Convert text to vector
X = vectorizer.transform([clean])

# Predict
prediction = model.predict(X)[0]

print("Prediction:", prediction)