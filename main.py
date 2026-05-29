import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
df = pd.read_csv("spam.csv", encoding="latin-1")

# Remove useless columns
df = df[['v1', 'v2']]

# Rename columns
df.columns = ['label', 'message']

# Convert labels
df['label'] = df['label'].map({ 
    'ham': 0,
    'spam': 1
})

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df['message'])
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print(predictions[:10])

accuracy = accuracy_score(y_test, predictions)
print("Accuracy:", accuracy)

import joblib

joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print(X_train.shape)
print(X_test.shape)

print(df.head())
print(df.shape)
print(X.shape)