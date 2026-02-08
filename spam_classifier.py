import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Loading dataset
data = pd.read_csv("spam.csv", encoding="latin-1")

# Keeping required columns only
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Encoding labels (ham = 0, spam = 1)
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Splitting data
X = data['message']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1, 2),
    max_df=0.95,
    min_df=2
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Naive Bayes Model
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

# Logistic Regression Model
lr_model = LogisticRegression(max_iter=1000, class_weight='balanced')
lr_model.fit(X_train_tfidf, y_train)

# Support Vector Machine Model (Final Model)
svm_model = LinearSVC(class_weight='balanced')
svm_model.fit(X_train_tfidf, y_train)

# Evaluation function
def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    return y_pred

# Evaluating models
nb_pred = evaluate_model(nb_model, X_test_tfidf, y_test, "Naive Bayes")
lr_pred = evaluate_model(lr_model, X_test_tfidf, y_test, "Logistic Regression")
svm_pred = evaluate_model(svm_model, X_test_tfidf, y_test, "Support Vector Machine")

# Confusion Matrix for SVM
cm = confusion_matrix(y_test, svm_pred)
plt.imshow(cm)
plt.title("Confusion Matrix - SVM")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.show()

# Real-time spam prediction function
def predict_spam(email_text):
    email_tfidf = vectorizer.transform([email_text])
    prediction = svm_model.predict(email_tfidf)
    return "Spam" if prediction[0] == 1 else "Ham"

# Sample testing
print(predict_spam("Congratulations! You won a free lottery"))
print(predict_spam("Hi, are we meeting tomorrow?"))