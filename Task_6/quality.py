# -------------------------------------------------------------
# Wine Quality Prediction using ML Classifiers
# -------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =====================================================
# 1. Load Dataset
# =====================================================
df = pd.read_csv("WineQT.csv")  

print("First 5 Rows of Dataset:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())


# =====================================================
# 2. Data Cleaning
# =====================================================
df = df.dropna()

# Save cleaned dataset
df.to_csv("Cleaned_WineQT.csv", index=False)


# =====================================================
# 3. Feature Selection
# =====================================================
X = df.drop(["quality", "Id"], axis=1)
y = df["quality"]

# =====================================================
# 4. Train-Test Split
# =====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# =====================================================
# 5. Feature Scaling
# =====================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# =====================================================
# 6. Train Models
# =====================================================

# ---- Random Forest ----
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# ---- SGD Classifier ----
sgd = SGDClassifier(max_iter=1000, tol=1e-3)
sgd.fit(X_train_scaled, y_train)
sgd_pred = sgd.predict(X_test_scaled)

# ---- Support Vector Classifier ----
svc = SVC()
svc.fit(X_train_scaled, y_train)
svc_pred = svc.predict(X_test_scaled)


# =====================================================
# 7. Model Evaluation
# =====================================================
rf_acc = accuracy_score(y_test, rf_pred)
sgd_acc = accuracy_score(y_test, sgd_pred)
svc_acc = accuracy_score(y_test, svc_pred)

print("\n----- Model Accuracies -----")
print("Random Forest Accuracy:", rf_acc)
print("SGD Classifier Accuracy:", sgd_acc)
print("SVC Accuracy:", svc_acc)

# Save accuracy results
accuracy_df = pd.DataFrame({
    "Model": ["Random Forest", "SGD Classifier", "SVC"],
    "Accuracy": [rf_acc, sgd_acc, svc_acc]
})

accuracy_df.to_csv("Model_Accuracies.csv", index=False)


# =====================================================
# 8. Visualization – Heatmap
# =====================================================
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=False, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("Correlation_Heatmap.png")
plt.show()

# =====================================================
# 9. Visualization – Quality Count Plot
# =====================================================
plt.figure(figsize=(7, 5))
sns.countplot(x=df["quality"])
plt.title("Wine Quality Counts")
plt.tight_layout()
plt.savefig("Quality_Counts.png")
plt.show()

# =====================================================
# 10. Confusion Matrix for Best Model (Random Forest)
# =====================================================
cm = confusion_matrix(y_test, rf_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d")
plt.title("Confusion Matrix – Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("RandomForest_ConfusionMatrix.png")
plt.show()