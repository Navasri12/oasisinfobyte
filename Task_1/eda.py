import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import math
from datetime import datetime

# ---------- Configure ----------
FILENAME = "Fashion_Retail_Sales.csv"

base_folder = os.getcwd()
dataset_path = os.path.join(base_folder, FILENAME)

if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Dataset not found at {dataset_path}. Place '{FILENAME}' in the same folder and retry.")

# ---------- Load ----------
df = pd.read_csv(dataset_path, encoding='utf-8', low_memory=False)
print(f"Loaded data: {df.shape} rows x columns. Path: {dataset_path}")

# ---------- Helpers: column inference ----------
def find_first(columns, df):
    for c in columns:
        if c in df.columns:
            return c
    return None

def infer_date_column(df):
    candidates = [
        "InvoiceDate","OrderDate","Date","SaleDate","transaction_date",
        "order_date","invoice_date","Date Purchase","DatePurchase","Purchase Date"
    ]
    c = find_first(candidates, df)
    if c:
        return c
    # fallback: detect a column with parseable dates
    for col in df.columns:
        sample = df[col].astype(str).dropna().head(30)
        if len(sample) == 0:
            continue
        parseable = 0
        for s in sample:
            try:
                pd.to_datetime(s)
                parseable += 1
            except Exception:
                pass
        if parseable >= max(1, len(sample)//2):
            return col
    return None

def infer_customer_column(df):
    candidates = ["CustomerID","Customer","CustID","client_id","customer_id","Buyer","Customer Reference ID","Customer Reference","Customer Ref"]
    return find_first(candidates, df)

def infer_product_column(df):
    candidates = ["ProductID","StockCode","SKU","Product","product_id","ItemCode","Item","Item Purchased","ItemPurchased","Item_Name"]
    return find_first(candidates, df)

def infer_qty_column(df):
    candidates = ["Quantity","Qty","quantity","qty","Units","NoOfItems"]
    return find_first(candidates, df)

def infer_price_column(df):
    candidates = ["UnitPrice","Price","Amount","unit_price","price","TotalPrice","Purchase Amount (USD)","Purchase Amount","Amount (USD)"]
    return find_first(candidates, df)

def infer_total_column(df):
    # columns that likely represent transaction totals
    candidates = [c for c in df.columns if 'total' in c.lower() or 'amount' in c.lower() or 'purchase amount' in c.lower()]
    return candidates[0] if len(candidates) else None

# ---------- Detect columns ----------
date_col = infer_date_column(df)
cust_col = infer_customer_column(df)
prod_col = infer_product_column(df)
qty_col = infer_qty_column(df)
price_col = infer_price_column(df)
total_col = infer_total_column(df)

print("Detected columns:")
print(" date_col ->", date_col)
print(" cust_col ->", cust_col)
print(" prod_col ->", prod_col)
print(" qty_col  ->", qty_col)
print(" price_col->", price_col)
print(" total_col->", total_col)

# ---------- Basic cleaning ----------
df = df.drop_duplicates().reset_index(drop=True)
# parse date
if date_col:
    df["__date"] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=False)
    parsed = df["__date"].notna().sum()
    print(f"Parsed dates: {parsed} non-null out of {len(df)} rows.")
else:
    df["__date"] = pd.NaT
    print("No date column detected; __date set to NaT.")

# ---------- Handle quantity/price/revenue ----------
# Case A: If there is a recognizable price and a quantity -> price * quantity = revenue
if qty_col and price_col:
    df["__quantity"] = pd.to_numeric(df[qty_col], errors="coerce")
    df["__price"] = pd.to_numeric(df[price_col], errors="coerce")
    df["__revenue"] = df["__quantity"] * df["__price"]
    print("Computed __revenue = __quantity * __price using detected qty and price columns.")
else:
    # Case B: If only a 'total/amount' column is present, treat it as revenue directly
    if total_col:
        df["__revenue"] = pd.to_numeric(df[total_col], errors="coerce")
        # if there is a quantity but no unit price, infer unit price = total / qty (if qty exists)
        if qty_col:
            df["__quantity"] = pd.to_numeric(df[qty_col], errors="coerce")
            # avoid divide by zero
            with np.errstate(divide='ignore', invalid='ignore'):
                df["__price"] = np.where(df["__quantity"].notna() & (df["__quantity"]!=0),
                                         df["__revenue"] / df["__quantity"], np.nan)
        else:
            df["__quantity"] = np.nan
            df["__price"] = np.nan
        print(f"Used '{total_col}' as __revenue (no separate price+qty).")
    else:
        # Case C: No total, price or qty — try to find any numeric money-like column
        possible_money = find_first([c for c in df.columns if any(k in c.lower() for k in ["amount","price","usd","total","purchase"])], df)
        if possible_money:
            df["__revenue"] = pd.to_numeric(df[possible_money], errors="coerce")
            df["__quantity"] = pd.to_numeric(df[qty_col], errors="coerce") if qty_col else np.nan
            df["__price"] = np.nan
            print(f"Used '{possible_money}' as __revenue fallback.")
        else:
            # final fallback: set revenue NaN and set quantity to 1
            df["__quantity"] = pd.to_numeric(df[qty_col], errors="coerce") if qty_col else 1
            df["__price"] = pd.to_numeric(df[price_col], errors="coerce") if price_col else np.nan
            df["__revenue"] = df["__quantity"] * df["__price"]
            print("No monetary/amount column found; attempted __revenue = qty * price (may be NaN).")

# If revenue still all NaN, try to use 'Purchase Amount (USD)' specifically
if df["__revenue"].isna().all():
    if "Purchase Amount (USD)" in df.columns:
        df["__revenue"] = pd.to_numeric(df["Purchase Amount (USD)"], errors="coerce")
        print("Filled __revenue from 'Purchase Amount (USD)'.")
    else:
        print("Warning: __revenue could not be computed for any rows. Many downstream analyses will be limited.")

# ---------- Additional case: handle missing customer or product columns ----------
# If customer column not found, try alternate names; if still missing, create anonymized customer id
if not cust_col or cust_col not in df.columns:
    alt = find_first(["Customer Reference ID","Customer Reference","Customer Ref","Cust Ref","Customer_ID"], df)
    if alt:
        cust_col = alt
        print(f"Using alternate customer column: {cust_col}")
    else:
        # create anonymized customer ids (based on row groups if an email/name-like column exists try to hash)
        # Use a deterministic approach so repeated runs produce same IDs
        df["_cust_anon_key"] = df.apply(lambda row: str(row.name), axis=1)  # fallback unique per row
        df["customer_anon_id"] = df["_cust_anon_key"].apply(lambda x: "cust_" + str(abs(hash(x)) % (10**9)))
        cust_col = "customer_anon_id"
        print("No customer column found; created 'customer_anon_id' for analysis.")

# If product column not found, try alternate names; if still missing, create anonymized product id
if not prod_col or prod_col not in df.columns:
    altp = find_first(["Item Purchased","Item","Product Name","ProductTitle"], df)
    if altp:
        prod_col = altp
        print(f"Using alternate product column: {prod_col}")
    else:
        df["_prod_anon_key"] = df.apply(lambda row: "row"+str(row.name), axis=1)
        df["product_anon_id"] = df["_prod_anon_key"].apply(lambda x: "prod_" + str(abs(hash(x)) % (10**9)))
        prod_col = "product_anon_id"
        print("No product column found; created 'product_anon_id' for analysis.")

# ---------- Prepare output filenames (in same folder) ----------
def out_path(name):
    return os.path.join(base_folder, name)

files_created = []

# ---------- Descriptive statistics ----------
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
desc_df = df[numeric_cols].agg(['count','mean','median','std','min','max']).transpose().reset_index().rename(columns={'index':'feature'})
desc_csv = out_path("eda_descriptive_stats.csv")
desc_df.to_csv(desc_csv, index=False)
files_created.append(desc_csv)
print("Saved descriptive stats to", desc_csv)

# ---------- Time series: monthly revenue ----------
if df["__date"].notna().sum() > 0 and df["__revenue"].notna().sum() > 0:
    ts = df.dropna(subset=["__date","__revenue"]).set_index("__date").resample("M")["__revenue"].sum()
    fig1 = plt.figure(figsize=(10,4))
    plt.plot(ts.index, ts.values)
    plt.title("Monthly Revenue")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.grid(True)
    plt.tight_layout()
    month_png = out_path("eda_monthly_revenue.png")
    fig1.savefig(month_png)
    plt.close(fig1)
    files_created.append(month_png)
    print("Saved monthly revenue plot to", month_png)
else:
    print("Skipping monthly revenue (insufficient date or revenue data).")

# ---------- Weekday revenue ----------
if df["__date"].notna().sum() > 0 and df["__revenue"].notna().sum() > 0:
    tmp = df.dropna(subset=["__date","__revenue"]).copy()
    tmp["weekday"] = tmp["__date"].dt.day_name()
    weekday_sales = tmp.groupby("weekday")["__revenue"].sum().reindex(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]).fillna(0)
    fig2 = plt.figure(figsize=(8,4))
    plt.bar(weekday_sales.index, weekday_sales.values)
    plt.title("Revenue by Weekday")
    plt.xlabel("Weekday")
    plt.ylabel("Revenue")
    plt.xticks(rotation=45)
    plt.tight_layout()
    weekday_png = out_path("eda_weekday_revenue.png")
    fig2.savefig(weekday_png)
    plt.close(fig2)
    files_created.append(weekday_png)
    print("Saved weekday revenue plot to", weekday_png)
else:
    print("Skipping weekday revenue (insufficient date or revenue).")

# ---------- Hour x Weekday heatmap ----------
if df["__date"].notna().sum() > 0 and df["__revenue"].notna().sum() > 0:
    tmp2 = df.dropna(subset=["__date","__revenue"]).copy()
    tmp2["hour"] = tmp2["__date"].dt.hour
    tmp2["weekday"] = tmp2["__date"].dt.day_name()
    pivot = tmp2.pivot_table(values="__revenue", index="weekday", columns="hour", aggfunc="sum").reindex(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]).fillna(0)
    fig3 = plt.figure(figsize=(12,4))
    plt.imshow(pivot.values, aspect='auto', interpolation='nearest')
    plt.colorbar(label="Revenue")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=90)
    plt.title("Heatmap: Revenue by Weekday and Hour")
    plt.tight_layout()
    heatmap_png = out_path("eda_heatmap_weekday_hour.png")
    fig3.savefig(heatmap_png)
    plt.close(fig3)
    files_created.append(heatmap_png)
    print("Saved heatmap to", heatmap_png)
else:
    print("Skipping heatmap (insufficient date/hour or revenue).")

# ---------- Top customers ----------
if cust_col and cust_col in df.columns:
    cust_agg = df.groupby(cust_col).agg(total_revenue = ("__revenue", "sum"), total_qty = ("__quantity", "sum"), orders = ("__revenue", "count"))
    cust_agg = cust_agg.sort_values("total_revenue", ascending=False).reset_index()
    top_customers_csv = out_path("top_customers.csv")
    cust_agg.to_csv(top_customers_csv, index=False)
    files_created.append(top_customers_csv)
    print("Saved top_customers to", top_customers_csv)
else:
    print("Customer column not found for aggregation (unexpected).")

# ---------- Top products ----------
if prod_col and prod_col in df.columns:
    prod_agg = df.groupby(prod_col).agg(total_revenue = ("__revenue", "sum"), total_qty = ("__quantity", "sum"), orders = ("__revenue", "count"))
    prod_agg = prod_agg.sort_values("total_revenue", ascending=False).reset_index()
    top_products_csv = out_path("top_products.csv")
    prod_agg.to_csv(top_products_csv, index=False)
    files_created.append(top_products_csv)
    print("Saved top_products to", top_products_csv)
else:
    print("Product column not found for aggregation (unexpected).")

# ---------- Correlation matrix (numeric features) ----------
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if len(numeric_cols) >= 2:
    corr_df = df[numeric_cols].corr()
    fig4 = plt.figure(figsize=(6,5))
    plt.imshow(corr_df.values, aspect='auto', interpolation='nearest')
    plt.colorbar(label="correlation")
    plt.xticks(range(len(corr_df.columns)), corr_df.columns, rotation=90)
    plt.yticks(range(len(corr_df.index)), corr_df.index)
    plt.title("Correlation matrix (numeric features)")
    plt.tight_layout()
    corr_png = out_path("eda_correlation_matrix.png")
    fig4.savefig(corr_png)
    plt.close(fig4)
    files_created.append(corr_png)
    # also save CSV version
    corr_csv = out_path("eda_correlation_matrix.csv")
    corr_df.to_csv(corr_csv)
    files_created.append(corr_csv)
    print("Saved correlation matrix (png + csv) to", corr_png, "and", corr_csv)
else:
    print("Not enough numeric columns to compute correlation matrix.")

# ---------- Summary (small table) ----------
summary = {
    "total_revenue_sum": df["__revenue"].sum(skipna=True),
    "total_rows": len(df),
    "unique_customers": int(df[cust_col].nunique()) if cust_col and cust_col in df.columns else np.nan,
    "unique_products": int(df[prod_col].nunique()) if prod_col and prod_col in df.columns else np.nan,
    "date_min": df["__date"].min() if df["__date"].notna().any() else None,
    "date_max": df["__date"].max() if df["__date"].notna().any() else None
}
summary_df = pd.DataFrame(list(summary.items()), columns=["insight","value"])
summary_csv = out_path("eda_summary.csv")
summary_df.to_csv(summary_csv, index=False)
files_created.append(summary_csv)
print("Saved summary to", summary_csv)

# ---------- Recommendations (simple heuristics) ----------
recommendations = []
# time-series based check
if df["__date"].notna().sum() > 0 and df["__revenue"].notna().sum() > 0:
    recent_ts = df.dropna(subset=["__date","__revenue"]).set_index("__date").resample("M")["__revenue"].sum().dropna()
    if len(recent_ts) >= 6:
        last3_mean = recent_ts.tail(3).mean()
        prev3_mean = recent_ts.tail(6).head(3).mean()
        if prev3_mean > 0 and last3_mean < prev3_mean * 0.95:
            recommendations.append("Recent revenue decreased ~ consider promotions, revisit marketing allocation for recent months.")
    recommendations.append("Consider tracking customer lifetime value (LTV) and cohort retention if not tracked.")
else:
    recommendations.append("Add/standardize a date and total/revenue column to enable time-series analysis.")

if cust_col:
    recommendations.append("Segment top customers (top 10%) for loyalty offers and personalized campaigns.")
if prod_col:
    recommendations.append("Promote best-selling SKUs and analyze underperformers for discounting / discontinuation.")
if total_col:
    recommendations.append(f"'{total_col}' used as source of transaction revenue; ensure it's consistent and inclusive of taxes/shipping if relevant.")

rec_txt_path = out_path("eda_recommendations.txt")
with open(rec_txt_path, "w", encoding="utf-8") as f:
    f.write("\n".join(recommendations))
files_created.append(rec_txt_path)
print("Saved recommendations to", rec_txt_path)

# ---------- Print list of files created ----------
print("\nFiles created in the same folder as the dataset:")
for p in files_created:
    print(" -", os.path.basename(p))

print("\nEDA complete. Open the files above in the same folder as your dataset to review results.")
