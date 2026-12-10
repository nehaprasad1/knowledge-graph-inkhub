"""Extract rows with missing tags or collections: txt (id,title only) + csv + excel 3 cases."""
import os
import pandas as pd

try:
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CSV_FILE = "shopify_inkhub_data.csv"
OUT_TXT = "missing_tags_collection.txt"
OUT_CSV_SIMPLE = "missing_tags_collection_id_title.csv"
OUT_EXCEL = "missing_tags_collection_cases.xlsx"

def get_base_dir():
    return os.path.dirname(os.path.abspath(__file__))

def main():
    csv_path = os.path.join(get_base_dir(), CSV_FILE)
    out_txt = os.path.join(get_base_dir(), OUT_TXT)
    out_csv = os.path.join(get_base_dir(), OUT_CSV_SIMPLE)
    out_excel = os.path.join(get_base_dir(), OUT_EXCEL)

    df = pd.read_csv(csv_path, low_memory=False)
    print(f"Total rows: {len(df)}")

    tags_missing = df["tags"].isna() | (df["tags"].fillna("").astype(str).str.strip() == "")
    coll_missing = df["collections"].isna() | (df["collections"].fillna("").astype(str).str.strip() == "")

    only_tag = (tags_missing & ~coll_missing)
    only_coll = (~tags_missing & coll_missing)
    both = (tags_missing & coll_missing)

    print(f"Only tag missing: {int(only_tag.sum())}")
    print(f"Only collection missing: {int(only_coll.sum())}")
    print(f"Both missing: {int(both.sum())}")

    cols_full = ["id", "title", "handle", "tags", "collections", "collection_handles"]
    cols_full = [c for c in cols_full if c in df.columns]

    df_only_tag = df.loc[only_tag, cols_full].copy()
    df_only_tag["missing_case"] = "only_tag_missing"

    df_only_coll = df.loc[only_coll, cols_full].copy()
    df_only_coll["missing_case"] = "only_collection_missing"

    df_both = df.loc[both, cols_full].copy()
    df_both["missing_case"] = "both_missing"

    df_all = pd.concat([df_only_tag, df_only_coll, df_both], ignore_index=False)
    out_cols = ["missing_case"] + cols_full
    df_all = df_all[out_cols]

    # --- TXT: only id and title ---
    txt_cols = ["id", "title"]
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"Rows with missing tags or collections: {len(df_all)} / {len(df)}\n")
        f.write(f"only_tag_missing: {len(df_only_tag)}, only_collection_missing: {len(df_only_coll)}, both_missing: {len(df_both)}\n")
        f.write("=" * 80 + "\n\n")
        for idx, row in df_all.iterrows():
            f.write(f"Row index: {idx}\n")
            for c in txt_cols:
                val = row[c]
                if pd.isna(val):
                    val = ""
                f.write(f"{c}: {val}\n")
            f.write("-" * 80 + "\n")
    print(f"Wrote txt (id,title only): {out_txt}")

    # --- CSV converted from txt content: id,title ---
    df_all[txt_cols].to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Wrote csv (id,title only): {out_csv} ({len(df_all)} rows)")

    # --- EXCEL separated into 3 cases + labeled combined (full cols) ---
    with pd.ExcelWriter(out_excel, engine="openpyxl") as writer:
        df_all.to_excel(writer, sheet_name="all_labeled", index=False)
        df_only_tag.to_excel(writer, sheet_name="only_tag_missing", index=False)
        df_only_coll.to_excel(writer, sheet_name="only_collection_missing", index=False)
        df_both.to_excel(writer, sheet_name="both_missing", index=False)
    print(f"Wrote excel: {out_excel}")

if __name__ == "__main__":
    main()
