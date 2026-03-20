# =============================================================
# 📧 SPAM EMAIL DETECTOR
# =============================================================
# WHAT THIS PROJECT DOES:
# Classifies SMS messages as Spam or Ham (not spam)
# using Naive Bayes — a probabilistic ML algorithm
#
# WHAT'S NEW TODAY:
# - Naive Bayes algorithm (brand new!)
# - CountVectorizer (different from TF-IDF)
# - Comparing CountVectorizer vs TF-IDF
# - Handling imbalanced classes
# - WordCloud visualization
# =============================================================


# ===== IMPORTS =====
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import re
import string

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix)
import warnings
warnings.filterwarnings('ignore')

nltk.download('stopwords')

print("✅ Libraries imported!")


# =============================================================
# STEP 1 — LOAD AND EXPLORE DATA
# =============================================================

df = pd.read_csv('data/spam.csv', encoding='latin-1')

# Keep only first 2 columns and rename them
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

print("\n📊 Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nLabel distribution:")
print(df['label'].value_counts())
print(f"\nSpam percentage: {df['label'].value_counts()['spam']/len(df)*100:.1f}%")


# =============================================================
# STEP 2 — EDA VISUALIZATIONS
# =============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Plot 1: Spam vs Ham count
sns.countplot(data=df, x='label', palette='Set2', ax=axes[0])
axes[0].set_title('Spam vs Ham Distribution')
axes[0].set_xlabel('Label')
axes[0].set_ylabel('Count')

# Plot 2: Message length distribution
df['msg_length'] = df['message'].apply(len)
df[df['label']=='spam']['msg_length'].hist(ax=axes[1], alpha=0.7,
                                            label='Spam', color='red',
                                            bins=30)
df[df['label']=='ham']['msg_length'].hist(ax=axes[1], alpha=0.7,
                                           label='Ham', color='green',
                                           bins=30)
axes[1].set_title('Message Length — Spam vs Ham')
axes[1].set_xlabel('Message Length')
axes[1].legend()

plt.tight_layout()
plt.savefig('eda_plots.png')
plt.show()
print("\n✅ EDA plot saved!")

# Interesting insight
print(f"\n📊 Average message length:")
print(f"   Spam: {df[df['label']=='spam']['msg_length'].mean():.0f} characters")
print(f"   Ham : {df[df['label']=='ham']['msg_length'].mean():.0f} characters")


# =============================================================
# STEP 3 — TEXT CLEANING
# =============================================================
# Same concept as Day 1 (Sentiment Analysis)
# but we also remove punctuation this time

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()                                  # lowercase
    text = re.sub(r'\d+', '', text)                      # remove numbers
    text = text.translate(                               # remove punctuation
        str.maketrans('', '', string.punctuation))
    text = text.split()                                  # split to words
    text = [w for w in text if w not in stop_words]     # remove stopwords
    return ' '.join(text)

df['clean_message'] = df['message'].apply(clean_text)

print("\nBefore cleaning:")
print(df['message'][0])
print("\nAfter cleaning:")
print(df['clean_message'][0])


# =============================================================
# STEP 4 — ENCODE LABELS
# =============================================================
# spam → 1, ham → 0

df['label_num'] = df['label'].map({'spam': 1, 'ham': 0})

print(f"\nSpam = 1, Ham = 0")
print(df[['label', 'label_num']].head())


# =============================================================
# STEP 5 — SPLIT DATA
# =============================================================

X = df['clean_message']
y = df['label_num']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")


# =============================================================
# STEP 6 — VECTORIZATION
# =============================================================
# CountVectorizer: counts how many times each word appears
# TF-IDF: weighs words by importance (used in Day 1)
# Today we compare BOTH!

# CountVectorizer
cv  = CountVectorizer(max_features=5000)
X_train_cv = cv.fit_transform(X_train)
X_test_cv  = cv.transform(X_test)

# TF-IDF
tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

print("\n✅ Vectorization done!")
print(f"CountVectorizer shape: {X_train_cv.shape}")
print(f"TF-IDF shape         : {X_train_tfidf.shape}")


# =============================================================
# STEP 7 — NAIVE BAYES (NEW ALGORITHM!)
# =============================================================
# Naive Bayes works on PROBABILITY
# It asks: "Given these words, what's the probability
# this message is spam?"
#
# It's called "Naive" because it assumes each word
# is INDEPENDENT of other words — naive but works great
# for text classification!
#
# MultinomialNB = best for word count data

print("\n🧮 Training Naive Bayes...")

# With CountVectorizer
nb_cv = MultinomialNB()
nb_cv.fit(X_train_cv, y_train)
nb_cv_pred = nb_cv.predict(X_test_cv)
nb_cv_acc  = accuracy_score(y_test, nb_cv_pred)

# With TF-IDF
nb_tfidf = MultinomialNB()
nb_tfidf.fit(X_train_tfidf, y_train)
nb_tfidf_pred = nb_tfidf.predict(X_test_tfidf)
nb_tfidf_acc  = accuracy_score(y_test, nb_tfidf_pred)

print(f"Naive Bayes + CountVectorizer: {nb_cv_acc*100:.2f}%")
print(f"Naive Bayes + TF-IDF         : {nb_tfidf_acc*100:.2f}%")


# =============================================================
# STEP 8 — COMPARE WITH LOGISTIC REGRESSION
# =============================================================

print("\n📐 Training Logistic Regression for comparison...")
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_tfidf, y_train)
lr_pred = lr.predict(X_test_tfidf)
lr_acc  = accuracy_score(y_test, lr_pred)
print(f"Logistic Regression + TF-IDF : {lr_acc*100:.2f}%")


# =============================================================
# STEP 9 — MODEL COMPARISON
# =============================================================

print("\n📊 Model Comparison:")
print(f"{'Model':<40} {'Accuracy':<10}")
print("-" * 50)
print(f"{'Naive Bayes + CountVectorizer':<40} {nb_cv_acc*100:.2f}%")
print(f"{'Naive Bayes + TF-IDF':<40} {nb_tfidf_acc*100:.2f}%")
print(f"{'Logistic Regression + TF-IDF':<40} {lr_acc*100:.2f}%")


# =============================================================
# STEP 10 — DETAILED REPORT (BEST MODEL)
# =============================================================

print("\n📋 Detailed Report (Naive Bayes + CountVectorizer):")
print(classification_report(y_test, nb_cv_pred,
                             target_names=['Ham', 'Spam']))

# Confusion Matrix
cm = confusion_matrix(y_test, nb_cv_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham', 'Spam'],
            yticklabels=['Ham', 'Spam'])
plt.title('Confusion Matrix — Naive Bayes')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()
print("✅ Confusion matrix saved!")


# =============================================================
# STEP 11 — PREDICT ON CUSTOM MESSAGES
# =============================================================

def predict_spam(message):
    cleaned  = clean_text(message)
    vector   = cv.transform([cleaned])
    pred     = nb_cv.predict(vector)[0]
    prob     = nb_cv.predict_proba(vector)[0]
    label    = "🚨 SPAM" if pred == 1 else "✅ HAM (Not Spam)"
    score    = prob[1] if pred == 1 else prob[0]
    print(f"\nMessage : {message[:70]}")
    print(f"Result  : {label}")
    print(f"Confidence: {score*100:.1f}%")

# Test with real examples
predict_spam("Congratulations! You've won a FREE iPhone. Click here to claim now!")
predict_spam("Hey, are we still meeting for lunch tomorrow?")
predict_spam("URGENT: Your account has been compromised. Call us immediately!")
predict_spam("Can you please send me the notes from today's class?")
predict_spam("WIN £1000 cash! Text WIN to 80085 now! T&C apply.")

print("\n🎉 Project Complete!")