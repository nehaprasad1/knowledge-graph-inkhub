"""Summarise tattoo product data by tag for AI wiki writing. Uses only pandas + stdlib."""
import os
import re
from collections import Counter, defaultdict

import pandas as pd

# ---- Settings (edit here) ----
INPUT_CSV = "products.csv"  # input file name
ONLY_ACTIVE = False  # True = keep only status == ACTIVE, False = use all products
PROMO_LABELS = {  # editable: cleaned labels to drop (lowercase, spaces)
    "b1g1",
    "b1g1 free",
    "bogo",
    "sale",
    "new",
    "new arrivals",
    "trending",
    "top selling",
    "best selling",
    "best selling 2026",
    "best sellers 2026",
    "buy 1 get 1 free",
    "buy 2 get 1 free",
    "new offer",
    "on sale",
}
PROMO_PREFIXES = ("products above", "products below")  # drop labels starting with these
BATCH_SIZE = 80
OUT_TXT = "terms_for_ai.txt"
OUT_CSV = "terms_for_ai.csv"

# ---- Helpers ----
def clean_label(raw):
    """Lowercase, -/_ to space, remove rupee sign, trim + collapse spaces."""
    s = str(raw).lower()
    s = s.replace("-", " ").replace("_", " ")
    s = s.replace("\u20b9", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def is_promo(label):
    """True if label should be removed as promo/offer or pure number."""
    if not label:
        return True
    if label in PROMO_LABELS:
        return True
    if label.startswith(PROMO_PREFIXES):
        return True
    if re.fullmatch(r"[\d\s]+", label):  # only numbers
        return True
    return False

def split_cell(cell):
    """Split a tags/collections/handles cell on '|' into raw pieces."""
    if cell is None:
        return []
    s = str(cell).strip()
    if not s or s.lower() == "nan":
        return []
    return [p for p in s.split("|") if p.strip()]

def main():
    base = os.path.dirname(os.path.abspath(__file__))
    in_path = os.path.join(base, INPUT_CSV)
    # 1. Read CSV with empty cells as empty strings
    if not os.path.exists(in_path):
        print(f"ERROR: file not found: {in_path}")
        print(f"Set INPUT_CSV at the top to your file (default 'products.csv').")
        return
    try:
        df = pd.read_csv(in_path, dtype=str, keep_default_na=False)
    except Exception as e:
        print(f"ERROR: could not read {in_path}: {e}")
        return
    # Check columns
    need = ["title", "tags", "collections", "collection_handles", "status"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        print(f"ERROR: missing columns in {INPUT_CSV}: {missing}")
        print(f"Found columns: {list(df.columns)}")
        if "title" not in df.columns:
            return
        for c in missing:  # treat missing label/status cols as empty
            if c != "title":
                df[c] = ""
    n_read = len(df)
    # 2. Optionally keep only ACTIVE
    if ONLY_ACTIVE and "status" in df.columns:
        df = df[df["status"].str.strip().str.upper() == "ACTIVE"].copy()
    # 3-5. Gather + clean labels per product, drop promos + dedupe
    prod_labels = []  # list of (title, [labels])
    for _, row in df.iterrows():
        title = str(row.get("title", "")).strip()
        raw = split_cell(row.get("tags", "")) + split_cell(row.get("collections", "")) + split_cell(row.get("collection_handles", ""))
        seen, uniq = set(), []
        for r in raw:
            lab = clean_label(r)
            if not lab or lab in seen or is_promo(lab):
                continue
            seen.add(lab)
            uniq.append(lab)
        if uniq and title:
            prod_labels.append((title, uniq))
        elif uniq:
            prod_labels.append((title or "(untitled)", uniq))
    # 6. Count, examples (up to 5), often_with (top 5 co-occurring)
    counts = Counter()
    examples = defaultdict(list)
    co = defaultdict(Counter)
    for title, labs in prod_labels:
        for lab in labs:
            counts[lab] += 1
            if len(examples[lab]) < 5:
                examples[lab].append(title)
        for i, a in enumerate(labs):
            for b in labs:
                if a != b:
                    co[a][b] += 1
    # 7. Sort by count desc, then name
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    # 8-9. Save txt, csv, batches
    lines = []
    for lab, n in ranked:
        ex = examples[lab][:5]
        top = [w for w, _ in co[lab].most_common(5)]
        lines.append(f"{lab} | {n} tattoos | e.g. {', '.join(ex)} | often with: {', '.join(top)}")
    txt_path = os.path.join(base, OUT_TXT)
    csv_path = os.path.join(base, OUT_CSV)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    pd.DataFrame([{
        "label": lab,
        "count": n,
        "examples": ", ".join(examples[lab][:5]),
        "often_with": ", ".join([w for w, _ in co[lab].most_common(5)]),
    } for lab, n in ranked]).to_csv(csv_path, index=False, encoding="utf-8")
    batch_files = []
    for i in range(0, len(lines), BATCH_SIZE):
        bp = os.path.join(base, f"terms_batch_{i // BATCH_SIZE + 1}.txt")
        with open(bp, "w", encoding="utf-8") as f:
            f.write("\n".join(lines[i:i + BATCH_SIZE]) + "\n")
        batch_files.append(bp)
    # 10. Print summary + full paths
    print(f"Products read: {n_read} (used {len(prod_labels)} with labels)")
    print(f"Labels written: {len(ranked)}")
    print(f"TXT: {txt_path}")
    print(f"CSV: {csv_path}")
    for bp in batch_files:
        print(f"Batch: {bp}")
    # 11. Colab auto-download, otherwise just paths above
    try:
        from google.colab import files as colab_files
        for p in [txt_path, csv_path] + batch_files:
            colab_files.download(p)
    except Exception:
        pass

if __name__ == "__main__":
    main()
