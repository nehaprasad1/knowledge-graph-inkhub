"""Load Shopify InkHub data from shopify_inkhub_data.csv"""
import os
import sys
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CSV_FILE = "shopify_inkhub_data.csv"

def get_csv_path():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_dir, CSV_FILE)

def load_data(path=None):
    path = path or get_csv_path()
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path, low_memory=False)
    df = df.drop(columns=["collection_handles", "totalInventory", "vendor", "id", "currency", "variant_count", "variant_skus", "variant_prices", "options", "image_url", "createdAt", "updatedAt"], errors="ignore")
    for col in ["tags", "collections"]:
        if col in df.columns:
            df[col] = df[col].str.replace(r"\s*\|\s*", ", ", regex=True)
    num_cols = df.select_dtypes(include="number").columns.tolist()
    for col in num_cols:
        if df[col].isna().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    df = df.fillna("")
    return df

def main():
    path = get_csv_path()
    print(f"Loading: {path}")
    df = load_data(path)
    print(f"\nShape (rows, cols): {df.shape}")
    print(f"\nColumns ({len(df.columns)}):")
    for c in df.columns:
        print(f" - {c}")
    print("\nDtypes:")
    print(df.dtypes)
    print("\nFirst 5 rows:")
    print(df.head(5).to_string())
    print("\nMissing values per column:")
    print(df.isna().sum())
    print("\nNumeric summary:")
    print(df.describe(include='all').to_string())
    print("\nNumeric skew (to justify median imputation):")
    print(df.select_dtypes(include="number").skew().to_string())

if __name__ == "__main__":
    main()
