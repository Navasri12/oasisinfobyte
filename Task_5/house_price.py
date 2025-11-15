# ----------------------------------------------
# Predicting House Prices using Linear Regression
# ----------------------------------------------

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# =====================================
# 1. Load Dataset
# =====================================
df = pd.read_csv("Housing.csv")    # Make sure Housing.csv is in the same folder
print("First 5 Rows of Dataset:")
print(df.head())

# =====================================
# 2. Data Exploration
# =====================================
print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# =====================================
# 3. Data Preprocessing
# =====================================
df_encoded = pd.get_dummies(df, drop_first=True)

# =====================================
# 4. Feature Selection
# =====================================
X = df_encoded.drop("price", axis=1)
y = df_encoded["price"]

# =====================================
# 5. Split Dataset into Train & Test
# =====================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =====================================
# 6. Train Linear Regression Model
# =====================================
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# =====================================
# 7. Predictions
# =====================================
y_pred = model.predict(X_test)

# =====================================
# 8. Model Evaluation
# =====================================
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n----- Model Evaluation -----")
print("Mean Squared Error (MSE):", mse)
print("R² Score:", r2)

# =====================================
# 9. Save Evaluation Report
# =====================================
with open("model_report.txt", "w") as f:
    f.write("Linear Regression House Price Prediction Report\n")
    f.write("=================================================\n")
    f.write(f"Mean Squared Error (MSE): {mse}\n")
    f.write(f"R² Score: {r2}\n")

print("Model report saved as: model_report.txt")

# =====================================
# 10. Save Predictions to CSV
# =====================================
results_df = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

results_df.to_csv("predictions_output.csv", index=False)

print("Predictions saved as: predictions_output.csv")

# =====================================
# 11. Scatter Plot: Actual vs Predicted
# =====================================
plt.figure(figsize=(7,5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.savefig("actual_vs_predicted_scatter.png")
plt.close()

print("Scatter plot saved as: actual_vs_predicted_scatter.png")

# =====================================
# 12. Linear Plot for Predictions
# =====================================
plt.figure(figsize=(8,5))
plt.plot(y_test.values, label="Actual Prices")
plt.plot(y_pred, label="Predicted Prices")
plt.xlabel("Data Points")
plt.ylabel("Prices")
plt.title("Linear Plot: Actual vs Predicted Prices")
plt.legend()
plt.savefig("linear_plot.png")
plt.close()


