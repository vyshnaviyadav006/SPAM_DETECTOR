import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from preprocess import clean_text

# Read dataset
df = pd.read_csv("../Dataset/spam.csv")   # <-- Correct function and folder name

# Clean text
df["clean"] = df["message"].apply(clean_text)

# Convert text to vectors
vectorizer = TfidfVectorizer()            # <-- Correct spelling
X = vectorizer.fit_transform(df["clean"])
y = df["label"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# Save model
joblib.dump(model, "../model.pkl")        # <-- Use .pkl
joblib.dump(vectorizer, "../vectorizer.pkl")

print("Model trained and saved!")