# ============================================================
# Spam Email Detection — Linear Regression
# Labels: 1 = SPAM,  0 = NOT SPAM
# ============================================================

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.feature_extraction.text import TfidfVectorizer

# ── STEP 1: LOAD CSV ─────────────────────────────────────────
df = pd.read_csv(r"C:\Users\HP\Desktop\machine learning\spam_dataset .csv")

X_text = df["email"]
y      = df["label"]          # 1 = spam, 0 = not spam

# ── STEP 2: TEXT → NUMBERS (TF-IDF) ─────────────────────────
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X_text)

# ── STEP 3: TRAIN LINEAR REGRESSION ─────────────────────────
model = LinearRegression()
model.fit(X, y)

# ── STEP 4: PREDICT FUNCTION ────────────────────────────────
def predict(email):
    X_test    = vectorizer.transform([email.lower().strip()])
    raw_score = model.predict(X_test)[0]
    label     = 1 if raw_score >= 0.5 else 0
    result    = "SPAM" if label == 1 else "NOT SPAM"
    print(f"\n Email  : {email}")
    print(f" Score  : {round(raw_score, 4)}")
    print(f" Label  : {label}  ->  {result}")
    print("-" * 50)

# ── STEP 5: INTERACTIVE INPUT ────────────────────────────────
print("=" * 50)
print("  LINEAR REGRESSION — SPAM DETECTOR")
print("  'exit' likho band karne ke liye")
print("=" * 50)

while True:
    email = input("\n Email likhein: ").strip()
    if email.lower() == "exit":
        print("\n Band ho gaya!")
        break
    if email == "":
        print("  Kuch likho pehle!")
        continue
    predict(email)
