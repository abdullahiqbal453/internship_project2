import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Sample Dataset
data = {
    'feedback': [
        'The mentors were very supportive',
        'Workload was too high',
        'I learned many new skills',
        'Communication was poor',
        'Great learning environment',
        'Not enough guidance from supervisor'
    ],
    'sentiment': [
        'Positive',
        'Negative',
        'Positive',
        'Negative',
        'Positive',
        'Negative'
    ]
}

df = pd.DataFrame(data)

# Features and Labels
X = df['feedback']
y = df['sentiment']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert Text to Numerical Features
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train Logistic Regression Model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Predictions
y_pred = model.predict(X_test_vec)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Test New Feedback
new_feedback = ["The internship provided excellent learning opportunities"]
new_feedback_vec = vectorizer.transform(new_feedback)

prediction = model.predict(new_feedback_vec)

print("\nFeedback:", new_feedback[0])
print("Predicted Sentiment:", prediction[0])