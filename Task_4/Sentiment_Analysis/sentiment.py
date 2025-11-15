"""
sentiment.py

Sentiment analysis pipeline for Twitter_Data.csv.
Uses WordPunctTokenizer to avoid needing punkt/punkt_tab resources.

Place Twitter_Data.csv in the same folder as this script and run.

Outputs saved to same folder:
 - twitter_cleaned.csv
 - label_mapping.json
 - X_y_split_info.txt
 - tfidf_vectorizer.joblib
 - MultinomialNB.joblib
 - LogisticRegression.joblib
 - metrics_summary.csv
 - classification_report_MultinomialNB.txt
 - classification_report_LogisticRegression.txt
 - confusion_matrix_MultinomialNB.png
 - confusion_matrix_LogisticRegression.png
 - roc_curves.png (if applicable)
 - top_features_logistic.csv
"""

import os
import re
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from collections import defaultdict

# NLP
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import WordPunctTokenizer

# sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix, roc_curve, auc)
from sklearn.preprocessing import LabelEncoder

# Ensure NLTK packages (attempt to download if missing; if offline, WordPunctTokenizer still works)
nltk_packages = ["wordnet", "omw-1.4", "stopwords", "vader_lexicon", "punkt"]
for pkg in nltk_packages:
    try:
        nltk.data.find(pkg)
    except Exception:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

from nltk.sentiment import SentimentIntensityAnalyzer

# ---------- Config ----------
FILENAME = "Twitter_Data.csv"
SAVE_FOLDER = os.getcwd()
RANDOM_STATE = 42
TEST_SIZE = 0.2

def outpath(name):
    return os.path.join(SAVE_FOLDER, name)

# ---------- 1) Load dataset ----------
if not os.path.exists(FILENAME):
    raise FileNotFoundError(f"Input file not found: {FILENAME}. Place Twitter_Data.csv in the same folder.")

df = pd.read_csv(FILENAME, low_memory=False)
print("Loaded dataset:", df.shape)

# ---------- 2) Detect text column and label column ----------
text_candidates = ["text", "tweet", "content", "message", "status"]
label_candidates = ["sentiment", "label", "target", "polarity"]

text_col = None
label_col = None

cols_lower = [c.lower() for c in df.columns]
for cand in text_candidates:
    for i, c in enumerate(cols_lower):
        if cand == c or cand in c:
            text_col = df.columns[i]
            break
    if text_col:
        break

for cand in label_candidates:
    for i, c in enumerate(cols_lower):
        if cand == c or cand in c:
            label_col = df.columns[i]
            break
    if label_col:
        break

if text_col is None:
    # fallback: choose first object/string column
    obj_cols = [c for c in df.columns if df[c].dtype == object]
    if obj_cols:
        text_col = obj_cols[0]
    else:
        raise ValueError("Could not detect a text column. Ensure your dataset has a text column.")

print("Detected text column:", text_col)
print("Detected label column:", label_col)

# ---------- 3) Basic cleaning of the dataframe ----------
# Keep only rows where text is not null/empty
df[text_col] = df[text_col].astype(str)
df = df[df[text_col].str.strip().astype(bool)].reset_index(drop=True)
print("Rows after removing empty text:", df.shape)

# ---------- 4) Text preprocessing function (WordPunctTokenizer) ----------
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
tokenizer = WordPunctTokenizer()

url_re = re.compile(r"https?://\S+|www\.\S+")
mention_re = re.compile(r"@\w+")
hashtag_re = re.compile(r"#(\w+)")
non_alphanum_re = re.compile(r"[^a-zA-Z0-9\s]")

def clean_text(s):
    s = str(s).lower()
    s = url_re.sub("", s)
    s = mention_re.sub("", s)
    # keep hashtag words but remove the hash symbol
    s = hashtag_re.sub(r"\1", s)
    s = non_alphanum_re.sub(" ", s)
    tokens = tokenizer.tokenize(s)  # WordPunctTokenizer avoids punkt/punkt_tab dependency
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1 and not t.isdigit()]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

# Apply cleaning
print("Cleaning text (this may take a while for large datasets)...")
df["clean_text"] = df[text_col].apply(clean_text)

# Save cleaned dataset
cleaned_csv = outpath("twitter_cleaned.csv")
df.to_csv(cleaned_csv, index=False, encoding="utf-8")
print("Saved cleaned CSV:", cleaned_csv)

# ---------- 5) Label handling ----------
if label_col and label_col in df.columns:
    labels = df[label_col].astype(str)
    labels = labels.str.strip().str.lower()
    df["label_raw"] = labels
else:
    # Fallback: use VADER to create labels (negative/neutral/positive)
    print("No label column detected. Auto-labeling tweets using VADER.")
    sia = SentimentIntensityAnalyzer()
    def vader_label(text):
        score = sia.polarity_scores(text)["compound"]
        if score >= 0.05:
            return "positive"
        elif score <= -0.05:
            return "negative"
        else:
            return "neutral"
    # apply vader on original text for best sentiment capture
    df["label_raw"] = df[text_col].apply(lambda x: vader_label(str(x)))

# Encode labels
le = LabelEncoder()
df["label"] = le.fit_transform(df["label_raw"])

# Convert mapping values to plain Python ints to ensure JSON serializable
label_mapping_np = dict(zip(le.classes_, le.transform(le.classes_)))
label_mapping = {str(k): int(v) for k, v in label_mapping_np.items()}

# Save label mapping safely
try:
    with open(outpath("label_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({"mapping": label_mapping, "classes": list(map(str, le.classes_))}, f, ensure_ascii=False, indent=2)
    print("Saved label_mapping.json")
except TypeError:
    # fallback: convert everything to str
    with open(outpath("label_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({"mapping": {str(k): str(int(v)) for k, v in label_mapping.items()}, "classes": list(map(str, le.classes_))}, f, ensure_ascii=False, indent=2)
    print("Saved label_mapping.json (fallback conversion)")

print("Label classes:", list(le.classes_))

# ---------- 6) Train/test split ----------
X = df["clean_text"].values
y = df["label"].values
stratify_arg = y if len(np.unique(y)) > 1 else None
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify_arg)

with open(outpath("X_y_split_info.txt"), "w", encoding="utf-8") as f:
    f.write(f"Total rows: {len(df)}\n")
    f.write(f"Train rows: {len(X_train)}\n")
    f.write(f"Test rows: {len(X_test)}\n")
    f.write(f"Label classes: {list(map(str, le.classes_))}\n")

# ---------- 7) Feature extraction (TF-IDF) ----------
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
joblib.dump(tfidf, outpath("tfidf_vectorizer.joblib"))
print("Saved TF-IDF vectorizer.")

# ---------- 8) Models: MultinomialNB and LogisticRegression ----------
models = {
    "MultinomialNB": MultinomialNB(alpha=1.0),
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
}

metrics_rows = []

for name, model in models.items():
    print(f"Training {name} ...")
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    metrics_rows.append({
        "model": name,
        "accuracy": float(acc),
        "precision_weighted": float(prec),
        "recall_weighted": float(rec),
        "f1_weighted": float(f1)
    })

    # classification report
    crep = classification_report(y_test, y_pred, target_names=list(map(str, le.classes_)), zero_division=0)
    with open(outpath(f"classification_report_{name}.txt"), "w", encoding="utf-8") as f:
        f.write(crep)

    # confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]),
           xticklabels=list(map(str, le.classes_)), yticklabels=list(map(str, le.classes_)),
           title=f"Confusion Matrix: {name}", ylabel='True label', xlabel='Predicted label')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    cm_filename = outpath(f"confusion_matrix_{name}.png")
    fig.savefig(cm_filename, dpi=150)
    plt.close(fig)
    print("Saved confusion matrix:", cm_filename)

    # Save the trained model
    model_filename = outpath(f"{name.replace(' ', '_')}.joblib")
    joblib.dump(model, model_filename)
    print("Saved model:", model_filename)

# Save metrics summary
metrics_df = pd.DataFrame(metrics_rows)
metrics_csv = outpath("metrics_summary.csv")
metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8")
print("Saved metrics summary:", metrics_csv)

# ---------- 9) ROC curves (if binary or multiclass with probabilities) ----------
n_classes = len(le.classes_)
plt.figure(figsize=(8,6))
has_roc = False

if n_classes == 2:
    from sklearn.preprocessing import label_binarize
    y_test_bin = label_binarize(y_test, classes=np.arange(n_classes)).ravel()
    model_for_proba = models.get("LogisticRegression", models.get("MultinomialNB"))
    if hasattr(model_for_proba, "predict_proba"):
        y_score = model_for_proba.predict_proba(X_test_tfidf)[:, 1]
        fpr, tpr, _ = roc_curve(y_test_bin, y_score)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"{type(model_for_proba).__name__} (AUC = {roc_auc:.3f})")
        has_roc = True
elif n_classes > 2:
    model_for_proba = models.get("LogisticRegression", None)
    if model_for_proba and hasattr(model_for_proba, "predict_proba"):
        from sklearn.preprocessing import label_binarize
        y_score = model_for_proba.predict_proba(X_test_tfidf)
        y_test_bin = label_binarize(y_test, classes=np.arange(n_classes))
        fpr = dict(); tpr = dict(); roc_auc = dict()
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        plt.plot(fpr["micro"], tpr["micro"], label=f"micro-average (AUC = {roc_auc['micro']:.3f})", lw=2)
        has_roc = True

if has_roc:
    plt.plot([0,1],[0,1],'k--', lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = outpath("roc_curves.png")
    plt.savefig(roc_path, dpi=150)
    plt.close()
    print("Saved ROC curves to:", roc_path)
else:
    print("Skipping ROC curves (no probability-supporting model or unsuitable label cardinality).")

# ---------- 10) Top features for Logistic Regression ----------
if "LogisticRegression" in models:
    lr = models["LogisticRegression"]
    if hasattr(lr, "coef_"):
        feature_names = tfidf.get_feature_names_out()
        coefs = lr.coef_
        if coefs.ndim == 1:
            top_idx_pos = np.argsort(coefs)[-30:][::-1]
            top_idx_neg = np.argsort(coefs)[:30]
            top_features = pd.DataFrame({
                "positive_feature": feature_names[top_idx_pos],
                "positive_coef": coefs[top_idx_pos],
                "negative_feature": feature_names[top_idx_neg],
                "negative_coef": coefs[top_idx_neg]
            })
        else:
            records = []
            for cls_idx, cls_name in enumerate(le.classes_):
                idx_sorted = np.argsort(coefs[cls_idx])
                top_pos = idx_sorted[-30:][::-1]
                for i_pos in top_pos:
                    records.append({"class": str(cls_name), "feature": feature_names[i_pos], "coef": float(coefs[cls_idx][i_pos])})
            top_features = pd.DataFrame(records)
        top_features.to_csv(outpath("top_features_logistic.csv"), index=False, encoding="utf-8")
        print("Saved top features for Logistic Regression to top_features_logistic.csv")
    else:
        print("Logistic Regression model has no .coef_ (skipping top features).")

print("\nAll done. Files saved into folder:", SAVE_FOLDER)
