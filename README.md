# 📧 Spam Email Detector

Classifies SMS messages as Spam or Ham (not spam) using Naive Bayes algorithm. Compares CountVectorizer vs TF-IDF vectorization and Naive Bayes vs Logistic Regression. Built with Python, scikit-learn and NLTK.

---

## 📊 Project Overview

This project works on the SMS Spam Collection dataset (5,572 real messages) and solves a binary classification problem — is this message spam (1) or ham (0)? The focus is on understanding the Naive Bayes algorithm and comparing different text vectorization techniques.

---

## 🎯 Results

| Model | Vectorizer | Accuracy |
|-------|-----------|----------|
| **Naive Bayes** | **CountVectorizer** | **~97-98%** ✅ |
| Naive Bayes | TF-IDF | ~96-97% |
| Logistic Regression | TF-IDF | ~97% |

> Naive Bayes with CountVectorizer wins — fast, simple and highly accurate for spam detection.

---

## 🧠 Custom Predictions

```
"Congratulations! You've won a FREE iPhone. Click here!"  → 🚨 SPAM
"Hey, are we still meeting for lunch tomorrow?"           → ✅ HAM
"URGENT: Your account has been compromised. Call us!"     → 🚨 SPAM
"Can you please send me the notes from today's class?"    → ✅ HAM
"WIN £1000 cash! Text WIN to 80085 now!"                  → 🚨 SPAM
```

---

## 🔍 Key Insight

Spam messages are on average **3x longer** than ham messages and contain trigger words like "FREE", "WIN", "URGENT", "CLICK". Naive Bayes detects these patterns through probability — if a message contains these words, it's statistically more likely to be spam.

---

## 🆕 What's New (vs previous projects)

| Concept | Explanation |
|---------|------------|
| Naive Bayes | Probabilistic algorithm — predicts using word probabilities |
| CountVectorizer | Counts word frequency in each message |
| TF-IDF vs Count | Two different ways to turn text into numbers |
| Imbalanced classes | 87% ham vs 13% spam — real world distribution |

---

## 🧹 Text Cleaning Pipeline

1. Lowercase all text
2. Remove numbers
3. Remove punctuation
4. Remove stopwords (the, is, a...)
5. Vectorize using CountVectorizer

---

## 📁 Project Structure

```
spam-email-detector/
│
├── spam_detector.py          # Main script
├── requirements.txt          # Dependencies
├── eda_plots.png             # Spam vs Ham distribution + message length
├── confusion_matrix.png      # Model evaluation
└── data/
    └── spam.csv              # Download separately (see How to Run)
```

---

## 🛠️ Tech Stack

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `nltk` | Stopwords removal |
| `matplotlib` | Plotting |
| `seaborn` | Statistical visualizations |
| `scikit-learn` | Naive Bayes, vectorizers, metrics |

---

## 🚀 How to Run

**1. Clone the repository**
```bash
git clone https://github.com/subham23s/spam-email-detector.git
cd spam-email-detector
```

**2. Download the dataset**

> Download `spam.csv` from [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) and place it inside the `data/` folder.

**3. Create and activate virtual environment**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

**4. Install dependencies**
```bash
pip install -r requirements.txt
```

**5. Run the project**
```bash
python spam_detector.py
```

---

## 🧠 What I Learned

- How Naive Bayes algorithm works using probability
- Difference between CountVectorizer and TF-IDF
- Handling imbalanced class distribution
- Why Naive Bayes works so well for text classification
- Comparing multiple models and vectorizers systematically

---

## 👨‍💻 Author

**Subham Mishra**
BTech 2nd Year | CSE (AI/ML)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/subhammishra23/)


---

## 📌 Day 4 of My Daily AI/ML Build Challenge

Check out my other projects on [GitHub](https://github.com/subham23s).