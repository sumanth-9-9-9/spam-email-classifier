# Spam Email Classifier
# Author: Sumanth
# Tech: Python, Scikit-learn, NLP

import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


# -----------------------------
# Step 1: Load Dataset
# -----------------------------
def load_data():
    data = pd.read_csv("spam.csv", encoding='latin-1')
    data = data[['label', 'message']]
    data['label'] = data['label'].map({'ham': 0, 'spam': 1})
    return data


# -----------------------------
# Step 2: Train Model
# -----------------------------
def train_model(data):
    X_train, X_test, y_train, y_test = train_test_split(
        data['message'], data['label'], test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)

    print("Model Accuracy:", accuracy)

    return model, vectorizer


# -----------------------------
# Step 3: Save Model
# -----------------------------
def save_model(model, vectorizer):
    pickle.dump(model, open("spam_model.pkl", "wb"))
    pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
    print("Model saved successfully!")


# -----------------------------
# Step 4: Load Model
# -----------------------------
def load_model():
    model = pickle.load(open("spam_model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
    return model, vectorizer


# -----------------------------
# Step 5: Predict Function
# -----------------------------
def predict_spam(message, model, vectorizer):
    message_vec = vectorizer.transform([message])
    result = model.predict(message_vec)

    if result[0] == 1:
        return "Spam ❌"
    else:
        return "Ham ✅"


# -----------------------------
# Step 6: Main Program
# -----------------------------
if __name__ == "__main__":
    print("🚀 Training Spam Classifier...")

    data = load_data()
    model, vectorizer = train_model(data)

    save_model(model, vectorizer)

    print("\n🔍 Test the model (type 'exit' to quit)\n")

    while True:
        user_input = input("Enter message: ")

        if user_input.lower() == "exit":
            break

        model, vectorizer = load_model()
        result = predict_spam(user_input, model, vectorizer)

        print("Prediction:", result)