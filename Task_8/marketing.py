# -----------------------------------------------------
# Google Play Store Analysis - Full Python Program
# -----------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# 1. Load Datasets
# =====================================================
apps = pd.read_csv("apps.csv")
reviews = pd.read_csv("user_reviews.csv")

print("First 5 Rows of Apps Dataset:")
print(apps.head())

print("\nApps Dataset Info:")
print(apps.info())

print("\nMissing Values in Apps:")
print(apps.isnull().sum())

# =====================================================
# 2. Data Cleaning
# =====================================================

# ----- Fix Size Column -----
def convert_size(size):
    if pd.isna(size):
        return np.nan

    size = str(size).strip()

    if "M" in size:
        return float(size.replace("M", "")) * 1024  # MB → KB
    elif "k" in size or "K" in size:
        return float(size.replace("k", "").replace("K", ""))  # Already KB
    elif size == "Varies with device":
        return np.nan
    else:
        return np.nan

apps["Size"] = apps["Size"].apply(convert_size)

# ----- Fix Price Column -----
apps["Price"] = apps["Price"].apply(lambda x: float(str(x).replace("$", "")))

# ----- Fix Installs Column -----
apps["Installs"] = apps["Installs"].apply(lambda x: str(x).replace("+", "").replace(",", ""))
apps["Installs"] = pd.to_numeric(apps["Installs"], errors='coerce')

# =====================================================
# 3. Saving Cleaned Dataset (same folder)
# =====================================================
apps.to_csv("Cleaned_Apps.csv", index=False)

# =====================================================
# 4. Category Distribution
# =====================================================
category_count = apps["Category"].value_counts()

plt.figure(figsize=(12, 6))
category_count.head(10).plot(kind="bar")
plt.xlabel("Category")
plt.ylabel("Number of Apps")
plt.title("Top 10 App Categories")
plt.tight_layout()
plt.savefig("Category_Distribution.png")
plt.show()


# =====================================================
# 5. Ratings Analysis
# =====================================================
plt.figure(figsize=(8, 5))
plt.hist(apps["Rating"].dropna(), bins=20)
plt.xlabel("Rating")
plt.ylabel("Number of Apps")
plt.title("Distribution of App Ratings")
plt.tight_layout()
plt.savefig("Rating_Distribution.png")
plt.show()

# =====================================================
# 6. Price vs Installs
# =====================================================
plt.figure(figsize=(8, 5))
plt.scatter(apps["Price"], apps["Installs"], alpha=0.5)
plt.xlabel("Price ($)")
plt.ylabel("Installs")
plt.title("Price vs Downloads")
plt.tight_layout()
plt.savefig("Price_vs_Installs.png")
plt.show()

# =====================================================
# 7. Sentiment Analysis
# =====================================================
reviews["Sentiment"] = reviews["Sentiment"].fillna("Unknown")
sentiment_count = reviews["Sentiment"].value_counts()

plt.figure(figsize=(7, 5))
sentiment_count.plot(kind="bar")
plt.title("User Review Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("Sentiment_Analysis.png")
plt.show()


# =====================================================
# 8. Save Sentiment Count
# =====================================================
sentiment_count.to_csv("Sentiment_Count.csv")

