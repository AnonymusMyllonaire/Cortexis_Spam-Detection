# 📌 Spam Classifier with User Input
import pandas as pd
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load Dataset
# (Download SMS Spam Collection dataset from Kaggle or UCI ML Repo and adjust path)
df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "message"]

# Convert labels to binary: spam=1, ham=0
df["label"] = df["label"].map({"ham": 0, "spam": 1})

print("Dataset shape:", df.shape)
print(df["label"].value_counts())

# 2. Preprocessing Function
def preprocess_text(text):
    text = text.lower()  # lowercase
    text = "".join([ch for ch in text if ch not in string.punctuation])  # remove punctuation
    return text

df["message"] = df["message"].apply(preprocess_text)

# 3. Features + Labels
X = df["message"]
y = df["label"]

# 4. Vectorization (TF-IDF)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X)

# 5. Train/Test Split (with stratify to balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Model (Logistic Regression with balanced weights)
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, y_train)

# 7. Evaluation
y_pred = model.predict(X_test)
print("\n📊 Model Performance:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 8. User Input Prediction
while True:
    user_msg = input("\n✉️ Enter a message (or type 'exit' to quit): ")
    if user_msg.lower() == "exit":
        break
    processed = preprocess_text(user_msg)
    vectorized = vectorizer.transform([processed])
    
    prediction = model.predict(vectorized)[0]
    proba = model.predict_proba(vectorized)[0]
    
    if prediction == 1:
        print(f"👉 Prediction: Spam 🚨 (Confidence: {proba[1]:.2f})")
    else:
        print(f"👉 Prediction: Not Spam ✅ (Confidence: {proba[0]:.2f})")
