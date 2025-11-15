import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ---------- Config ----------
CSV_NAME = "AB_NYC_2019.csv"
MAP_NAME = "New_York_City_.png"
OUT_PREFIX = "AB_NYC_2019"
SAVE_FOLDER = os.getcwd()  # same folder as script

# ---------- Helpers ----------
def outpath(fname):
    return os.path.join(SAVE_FOLDER, fname)

def snake_case_columns(cols):
    # simple normalization: strip, lowercase, replace spaces/slashes/dots with underscore
    return [(
        c.strip()
         .lower()
         .replace(" ", "_")
         .replace("/", "_")
         .replace(".", "_")
         .replace("-", "_")
    ) for c in cols]

# ---------- 1) Load ----------
if not os.path.exists(CSV_NAME):
    raise FileNotFoundError(f"CSV file not found in current folder: {CSV_NAME}")

df = pd.read_csv(CSV_NAME, low_memory=False)
print("Loaded CSV shape:", df.shape)

# Save a copy with duplicates removed (but before other changes) for auditing
df_deduped = df.drop_duplicates().reset_index(drop=True)
df_deduped.to_csv(outpath(f"{OUT_PREFIX}_deduped.csv"), index=False, encoding="utf-8")
print("Saved deduped CSV:", f"{OUT_PREFIX}_deduped.csv")

# ---------- 2) Standardize column names ----------
orig_cols = df.columns.tolist()
df.columns = snake_case_columns(orig_cols)
print("Normalized columns. Example columns:", df.columns[:10].tolist())

# ---------- 3) Preliminary checks & data integrity ----------
summary = []
summary.append(f"Original rows: {len(df)}")
summary.append(f"Rows after dedup: {len(df_deduped)}")
summary.append("Columns: " + ", ".join(df.columns.tolist()))

# ---------- 4) Missing data report ----------
missing = df.isna().sum().sort_values(ascending=False)
missing_pct = (df.isna().mean() * 100).sort_values(ascending=False)
missing_report = pd.concat([missing, missing_pct], axis=1)
missing_report.columns = ["missing_count", "missing_percent"]
missing_report.to_csv(outpath(f"{OUT_PREFIX}_missing_report.csv"), encoding="utf-8")
print("Saved missing report:", f"{OUT_PREFIX}_missing_report.csv")

# ---------- 5) Basic cleaning & type fixes ----------
df_clean = df.copy()

# Convert price field to numeric if exists (remove $ / commas)
if "price" in df_clean.columns:
    df_clean["price"] = pd.to_numeric(df_clean["price"], errors="coerce")

# Ensure latitude / longitude numeric
for col in ("latitude", "longitude"):
    if col in df_clean.columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

# Convert 'last_review' or any date columns to datetime if present
for c in df_clean.columns:
    if "date" in c or "review" in c:
        try:
            df_clean[c] = pd.to_datetime(df_clean[c], errors="coerce")
        except Exception:
            pass

# Standardize categorical columns: strip, lowercase
for c in df_clean.select_dtypes(include=["object"]).columns:
    df_clean[c] = df_clean[c].astype(str).str.strip()

# ---------- 6) Missing value handling (imputation) ----------
# Strategy:
# - Numeric: median
# - Categorical: mode (most frequent), otherwise 'Unknown'
# - Datetime: leave NaT (or could impute)
num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in df_clean.select_dtypes(include=["object"]).columns if c not in ["latitude","longitude"]]

impute_map = {}
for c in num_cols:
    median = df_clean[c].median(skipna=True)
    if pd.isna(median):
        # leave as-is if median cannot be computed
        impute_map[c] = None
    else:
        df_clean[c] = df_clean[c].fillna(median)
        impute_map[c] = median

for c in cat_cols:
    mode = None
    try:
        mode = df_clean[c].mode(dropna=True).iloc[0]
    except Exception:
        mode = None
    if mode is not None and mode != "nan":
        df_clean[c] = df_clean[c].fillna(mode)
        impute_map[c] = mode
    else:
        df_clean[c] = df_clean[c].fillna("Unknown")
        impute_map[c] = "Unknown"

# Record imputation summary
impute_summary = pd.Series(impute_map).rename("impute_value").reset_index().rename(columns={"index":"column"})
impute_summary.to_csv(outpath(f"{OUT_PREFIX}_impute_summary.csv"), index=False, encoding="utf-8")
print("Saved imputation summary:", f"{OUT_PREFIX}_impute_summary.csv")

# ---------- 7) Outlier detection (IQR) ----------
# Detect outliers for numeric columns using IQR rule and flag rows with any outlier
def detect_outliers_iqr(series, k=1.5):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return (series < lower) | (series > upper)

outlier_flags = pd.DataFrame(index=df_clean.index)
numeric_for_outliers = [c for c in num_cols if c not in ("latitude","longitude")]  # skip lat/lon perhaps
for c in numeric_for_outliers:
    if df_clean[c].notna().any():
        outlier_flags[c + "_outlier"] = detect_outliers_iqr(df_clean[c])

# Combine to find rows with any outlier
if not outlier_flags.empty:
    outlier_flags["any_outlier"] = outlier_flags.any(axis=1)
    outlier_rows = df_clean[outlier_flags["any_outlier"]].copy()
    # add which columns are outliers per row
    def outlier_columns(row_idx):
        cols = outlier_flags.columns[:-1]  # all per-col flags
        return [col.replace("_outlier","") for col in cols if outlier_flags.loc[row_idx, col]]
    if not outlier_rows.empty:
        outlier_rows["outlier_columns"] = outlier_rows.index.to_series().map(lambda idx: outlier_columns(idx))
        outlier_rows.to_csv(outpath(f"{OUT_PREFIX}_outliers.csv"), index=False, encoding="utf-8")
        print("Saved outliers file:", f"{OUT_PREFIX}_outliers.csv")
    else:
        print("No outliers found by IQR for numeric columns.")
else:
    print("No numeric columns found to perform outlier detection.")

# ---------- 8) Latitude/Longitude integrity: drop impossible coordinates ----------
if "latitude" in df_clean.columns and "longitude" in df_clean.columns:
    # valid NYC bounding box slightly expanded:
    lat_min, lat_max = 40.2, 41.0
    lon_min, lon_max = -74.5, -73.5
    bad_geo = ~df_clean["latitude"].between(lat_min, lat_max) | ~df_clean["longitude"].between(lon_min, lon_max)
    if bad_geo.any():
        nbad = bad_geo.sum()
        summary.append(f"Dropping {nbad} rows with invalid lat/lon.")
        df_clean = df_clean.loc[~bad_geo].reset_index(drop=True)
    else:
        summary.append("All lat/lon in expected NYC range.")

# ---------- 9) Save cleaned dataset ----------
cleaned_csv = outpath(f"{OUT_PREFIX}_cleaned.csv")
df_clean.to_csv(cleaned_csv, index=False, encoding="utf-8")
print("Saved cleaned dataset:", os.path.basename(cleaned_csv))

# ---------- 10) Visualizations ----------
sns.set(style="whitegrid")

# Missing heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.isna(), cbar=False)
plt.title("Missing Values Heatmap (original dataset)")
plt.tight_layout()
plt.savefig(outpath("missing_heatmap.png"), dpi=150)
plt.close()
print("Saved plot: missing_heatmap.png")

# Price histogram & boxplot if price exists
if "price" in df_clean.columns:
    plt.figure(figsize=(8,4))
    # histogram (clip extreme values for readability)
    plt.hist(df_clean["price"].clip(upper=df_clean["price"].quantile(0.99)), bins=50)
    plt.xlabel("Price (clipped at 99th percentile)")
    plt.ylabel("Count")
    plt.title("Price Distribution (99th percentile clipped)")
    plt.tight_layout()
    plt.savefig(outpath("price_histogram.png"), dpi=150)
    plt.close()
    print("Saved plot: price_histogram.png")

    plt.figure(figsize=(6,4))
    sns.boxplot(x=df_clean["price"].clip(upper=df_clean["price"].quantile(0.99)))
    plt.title("Price Boxplot (99th percentile clipped)")
    plt.tight_layout()
    plt.savefig(outpath("price_boxplot.png"), dpi=150)
    plt.close()
    print("Saved plot: price_boxplot.png")

# Numeric boxplots (for a few numeric columns)
num_plot_cols = numeric_for_outliers[:6]  # up to six columns
if num_plot_cols:
    plt.figure(figsize=(10,6))
    df_clean[num_plot_cols].boxplot(rot=45)
    plt.title("Boxplots for numeric columns")
    plt.tight_layout()
    plt.savefig(outpath("numeric_boxplots.png"), dpi=150)
    plt.close()
    print("Saved plot: numeric_boxplots.png")

# Latitude / Longitude scatter plotted on the provided map image (if available)
if os.path.exists(MAP_NAME) and "latitude" in df_clean.columns and "longitude" in df_clean.columns:
    try:
        img = plt.imread(MAP_NAME)
        # Prepare figure with background image
        plt.figure(figsize=(8,10))
        # determine extent from the data (slightly pad)
        lon_min_data, lon_max_data = df_clean["longitude"].min(), df_clean["longitude"].max()
        lat_min_data, lat_max_data = df_clean["latitude"].min(), df_clean["latitude"].max()
        pad_lon = (lon_max_data - lon_min_data) * 0.05
        pad_lat = (lat_max_data - lat_min_data) * 0.05
        extent = [lon_min_data - pad_lon, lon_max_data + pad_lon, lat_min_data - pad_lat, lat_max_data + pad_lat]

        plt.imshow(img, extent=extent, aspect='auto')
        plt.scatter(df_clean["longitude"], df_clean["latitude"], s=6, alpha=0.4, c='red', linewidths=0)
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.title("Listings (lat/lon) over NYC map")
        plt.tight_layout()
        plt.savefig(outpath("latlon_scatter_on_map.png"), dpi=200)
        plt.close()
        print("Saved plot: latlon_scatter_on_map.png")
    except Exception as e:
        print("Failed to produce lat/lon overlay plot:", str(e))
else:
    print("Map image not found or lat/lon not present — skipping lat/lon overlay plot.")

# ---------- 11) Summary & recommendations ----------
summary.append(f"Cleaned rows saved: {len(df_clean)}")
summary.append("Imputation summary saved to: " + f"{OUT_PREFIX}_impute_summary.csv")
summary.append("Outliers (IQR) saved to: " + f"{OUT_PREFIX}_outliers.csv" if os.path.exists(outpath(f"{OUT_PREFIX}_outliers.csv")) else "No outliers file created.")
summary_txt = "\n".join(summary)

with open(outpath(f"{OUT_PREFIX}_summary.txt"), "w", encoding="utf-8") as f:
    f.write("Data Cleaning Summary\n")
    f.write("=====================\n\n")
    f.write(summary_txt + "\n\n")
    f.write("Recommendations:\n")
    f.write("- Review/impute missing columns based on domain knowledge (especially review_scores, host-related fields).\n")
    f.write("- Investigate flagged outlier rows and confirm whether they are data errors or valid extreme values.\n")
    f.write("- Confirm lat/lon outlier removal threshold if your area of interest is larger/smaller.\n")
print("Saved summary and recommendations:", f"{OUT_PREFIX}_summary.txt")

print("\nAll done. Files saved into folder:", SAVE_FOLDER)
