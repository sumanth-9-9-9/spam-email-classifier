# 📧 Spam Email Classifier

## 🚀 Project Overview

This project is a **Spam Email Classifier** built using Python and Machine Learning techniques. It classifies messages as **Spam ❌** or **Ham (Not Spam) ✅** using Natural Language Processing and the Naive Bayes algorithm.

---

## 🧠 Features

* Classifies messages into Spam or Ham
* Uses **TF-IDF Vectorization** for text processing
* Trained using **Multinomial Naive Bayes**
* Saves and loads trained model using `pickle`
* Interactive user input for real-time prediction

---

## 🛠️ Technologies Used

* Python 🐍
* Pandas
* Scikit-learn
* Natural Language Processing (NLP)

---

## 📂 Project Structure

```
spam-email-classifier/
│
├── spam_classifier.py   # Main Python file
├── spam.csv             # Dataset
├── spam_model.pkl       # Saved model (auto-generated)
├── vectorizer.pkl       # Saved vectorizer (auto-generated)
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```
git clone https://github.com/your-username/spam-email-classifier.git
cd spam-email-classifier
```

### 2. Install dependencies

```
pip install pandas scikit-learn
```

### 3. Run the project

```
python spam_classifier.py
```

---

## ▶️ Usage

* Run the program
* Enter a message
* Get prediction:

  * **Spam ❌**
  * **Ham ✅**

Example:

```
Enter message: You won a free iPhone
Prediction: Spam ❌
```

---

## 📊 Model Details

* Vectorization: TF-IDF
* Algorithm: Multinomial Naive Bayes
* Evaluation Metric: Accuracy Score

---

## 💡 Future Improvements

* Use larger dataset for better accuracy
* Build a web interface using Streamlit
* Deploy the model online
* Add confusion matrix visualization

---

## 🎯 Learning Outcomes

* Learned basics of Natural Language Processing
* Implemented Machine Learning model
* Understood text vectorization techniques
* Built an end-to-end AI project

---

## 👨‍💻 Author

**Sumanth**
B.Tech CSE (AI & ML)

---

## ⭐ Support

If you like this project, give it a ⭐ on GitHub!
