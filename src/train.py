import requests
import zipfile
import io
import os
import pandas as pd
import nltk
import re
import joblib

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import numpy as np

# URL of the dataset
# url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

# Download the dataset
# response = requests.get(url)
# if response.status_code == 200:
#     print("Download successful")
# else:
#     print("Failed to download the dataset")

# Extract the dataset
# with zipfile.ZipFile(io.BytesIO(response.content)) as z:
#     z.extractall("sms_spam_collection")
#     print("Extraction successful")

# List the extracted files
# extracted_files = os.listdir("sms_spam_collection")
# print("Extracted files:", extracted_files)

# Load the dataset
df = pd.read_csv(
    "sms_spam_collection/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
)

# Display basic information about the dataset
# print("----------------------------------------------")
# print("-------------------- HEAD --------------------")
# print("----------------------------------------------")
# print(df.head())

# print("----------------------------------------------")
# print("-------------------- DESCRIBE --------------------")
# print("----------------------------------------------")
# print(df.describe())

# print("----------------------------------------------")
# print("-------------------- INFO --------------------")
# print("----------------------------------------------")
# print(df.info())

# Check for missing values
# print("Missing values:\n", df.isnull().sum())

# Check for duplicates
# print("Duplicate entries:", df.duplicated().sum())

# Remove duplicates if any
df = df.drop_duplicates()

# Download the necessary NLTK data files
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")

# print("=== BEFORE ANY PREPROCESSING ===")
# print(df.head(5))

# Convert all message text to lowercase
df["message"] = df["message"].str.lower()
#print("\n=== AFTER LOWERCASING ===")
#print(df["message"].head(5))

# Remove non-essential punctuation and numbers, keep useful symbols like $ and !
df["message"] = df["message"].apply(lambda x: re.sub(r"[^a-z\s$!]", "", x))
# print("\n=== AFTER REMOVING PUNCTUATION & NUMBERS (except $ and !) ===")
# print(df["message"].head(5))

# Split each message into individual tokens
df["message"] = df["message"].apply(word_tokenize)
# print("\n=== AFTER TOKENIZATION ===")
# print(df["message"].head(5))

# Define a set of English stop words and remove them from the tokens
stop_words = set(stopwords.words("english"))
# print("====STOP WORDSS ====")
# print(stop_words)
df["message"] = df["message"].apply(lambda x: [word for word in x if word not in stop_words])
# print("\n=== AFTER REMOVING STOP WORDS ===")
# print(df["message"].head(5))

# Stem each token to reduce words to their base form
stemmer = PorterStemmer()
df["message"] = df["message"].apply(lambda x: [stemmer.stem(word) for word in x])
# print("\n=== AFTER STEMMING ===")
# print(df["message"].head(5))

# Rejoin tokens into a single string for feature extraction
df["message"] = df["message"].apply(lambda x: " ".join(x))
# print("\n=== AFTER JOINING TOKENS BACK INTO STRINGS ===")
# print(df["message"].head(5))

# Initialize CountVectorizer with bigrams, min_df, and max_df to focus on relevant terms
vectorizer = CountVectorizer(min_df=1, max_df=0.9, ngram_range=(1, 2))
# Fit and transform the message column
X = vectorizer.fit_transform(df["message"])
# Labels (target variable)
y = df["label"].apply(lambda x: 1 if x == "spam" else 0)  # Converting labels to 1 and 0

# Build the pipeline by combining vectorization and classification
pipeline = Pipeline([
    ("vectorizer", vectorizer),
    ("classifier", MultinomialNB())
])

# Define the parameter grid for hyperparameter tuning
param_grid = {
    "classifier__alpha": [0.01, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 1.0]
}

# train/test split before grid search
X_train_text, X_test_text, y_train, y_test = train_test_split(df["message"], y, test_size=0.2, random_state=42)

# Perform the grid search with 5-fold cross-validation and the F1-score as metric
grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="f1"
)

# Fit the grid search on training data only
grid_search.fit(X_train_text, y_train)

# Extract the best model identified by the grid search
best_model = grid_search.best_estimator_
print("Best model parameters:", grid_search.best_params_)

# Evaluate on test set
y_pred = best_model.predict(X_test_text)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\nTest Set Evaluation:")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

# Example SMS messages for evaluation
new_messages = [
    "Congratulations! You've won a $1000 Walmart gift card. Go to http://bit.ly/1234 to claim now.",
    "Hey, are we still meeting up for lunch today?",
    "Urgent! Your account has been compromised. Verify your details here: www.fakebank.com/verify",
    "Reminder: Your appointment is scheduled for tomorrow at 10am.",
    "FREE entry in a weekly competition to win an iPad. Just text WIN to 80085 now!",
]

# Preprocess function that mirrors the training-time preprocessing
def preprocess_message(message):
    message = message.lower()
    message = re.sub(r"[^a-z\s$!]", "", message)
    tokens = word_tokenize(message)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [stemmer.stem(word) for word in tokens]
    return " ".join(tokens)

# Preprocess and vectorize messages
processed_messages = [preprocess_message(msg) for msg in new_messages]

# Transform preprocessed messages into feature vectors
X_new = best_model.named_steps["vectorizer"].transform(processed_messages)

# Predict with the trained classifier
predictions = best_model.named_steps["classifier"].predict(X_new)
prediction_probabilities = best_model.named_steps["classifier"].predict_proba(X_new)

# Display predictions and probabilities for each evaluated message
print("\nExample Predictions:")
for i, msg in enumerate(new_messages):
    prediction = "Spam" if predictions[i] == 1 else "Not-Spam"
    spam_probability = prediction_probabilities[i][1]
    ham_probability = prediction_probabilities[i][0]

    print(f"Message: {msg}")
    print(f"Prediction: {prediction}")
    print(f"Spam Probability: {spam_probability:.2f}")
    print(f"Not-Spam Probability: {ham_probability:.2f}")
    print("-" * 50)

# Save the trained model to a file for future use
model_filename = 'results/spam_detection_model.joblib'
joblib.dump(best_model, model_filename)

print(f"\nModel saved to {model_filename}")
