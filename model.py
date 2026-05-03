import pandas as pd
import pickle
from utils import clean_text
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("dataset.csv", encoding='latin1')

# Use correct column
df['Resume_str'] = df['Resume_str'].apply(clean_text)

# Features & Labels
X = df['Resume_str']
y = df['Category']

# OPTIONAL: speed up training (use subset)
df = df.sample(min(3000, len(df)), random_state=42)
X = df['Resume_str']
y = df['Category']

# TF-IDF
tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model & vectorizer
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(tfidf, open("tfidf.pkl", "wb"))

print("Model trained and saved!")