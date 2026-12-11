"""Clean the Shopify product export for the tattoo recommendation engine.

Usage:
    python clean.py data/<the product file>

Reads the CSV with empty cells as "" (never "nan"), drops custom/service
products, collects design labels with source weights, parses sizes/prices/
stock/live, dedupes titles, saves data/products_clean.csv + duplicates file,
and prints a data-quality report.
"""
import os
import re
import sys
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))

PROMO_EXACT = {
    "bogo", "b1g1", "b1g1 free", "sale", "new", "trending",
    "top selling", "best selling", "best selling 2026", "new arrivals",
    "new offer", "new tatts", "recents", "recently added",
    "all", "all designs",
    "buy 1 get 1 free", "buy 2 get 1 free",
    "new men's collection", "new mens collection",
}
PROMO_SUBSTR_PATTERNS = [
    re.compile(r"products?\s+(above|below)"),
    re.compile(r"\bbuy\s+\d+\s+get\b"),
    re.compile(r"\bbogo\b"),
    re.compile(r"\bb1g1\b"),
    re.compile(r"^best selling"),
    re.compile(r"^top selling"),
    re.compile(r"^new arrivals"),
    re.compile(r"^new offer"),
    re.compile(r"^new tatts"),
    re.compile(r"^recently added"),
    re.compile(r"\btrending\b"),
    re.compile(r"^sale$"),
    re.compile(r"^new$"),
    re.compile(r"^new\s"),
]
NUMBERS_ONLY = re.compile(r"^[\d\s\.\,\+\=\:\-\/xX×₹\$in]*$")
SIZE_INCH_RE = re.compile(r"(\d+(?:\.\d+)?)\s*inch", re.IGNORECASE)


def clean_cell(s):
    if s is None:
        return ""
    try:
        if pd.isna(s):
            return ""
    except Exception:
        pass
    s = str(s).strip()
    if s.lower() == "nan":
        return ""
    return s


def is_promo(label):
    l = label.strip().lower()
    if not l:
        return True
    if l in PROMO_EXACT:
        return True
    for pat in PROMO_SUBSTR_PATTERNS:
        if pat.search(l):
            return True
    # numbers only (e.g. "500", "11", "2") -> promo/junk
    tmp = l.replace("₹", "").replace("$", "").strip()
    if tmp and NUMBERS_ONLY.match(tmp):
        # keep labels that contain letters
        if not re.search(r"[a-z]", tmp):
            return True
    return False


def split_labels(raw, sep="|"):
    if not raw:
        return []
    return [p.strip() for p in str(raw).split(sep) if p.strip()]


def parse_float(s, default=0.0):
    try:
        return float(str(s).replace("₹", "").replace(",", "").strip())
    except Exception:
        return default


def parse_int(s, default=0):
    try:
        return int(float(str(s).strip()))
    except Exception:
        return default


def main():
    if len(sys.argv) < 2:
        print("Usage: python clean.py data/<the product file>")
        sys.exit(1)
    inp = sys.argv[1]
    if not os.path.isabs(inp):
        inp = os.path.join(BASE, inp)
    if not os.path.exists(inp):
        print(f"ERROR: file not found: {inp}")
        sys.exit(1)

    df = pd.read_csv(inp, dtype=str, keep_default_na=False).fillna("")
    # guarantee no "nan" text anywhere
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip()
        df[c] = df[c].apply(lambda s: "" if s.lower() == "nan" else s)
    total_in = len(df)

    # --- drop custom / service products ---
    def is_custom(row):
        t = str(row.get("title", "")).lower()
        return ("custom" in t) or ("additional price" in t)

    df["_custom"] = df.apply(is_custom, axis=1)
    dropped_custom = df[df["_custom"]].copy()
    df = df[~df["_custom"]].copy().drop(columns=["_custom"])

    # --- per-row label collection ---
    promo_removed_total = 0
    records = []
    for idx, row in df.iterrows():
        tags_raw = clean_cell(row.get("tags", ""))
        ptype_raw = clean_cell(row.get("productType", ""))
        coll_raw = clean_cell(row.get("collections", ""))
        handles_raw = clean_cell(row.get("collection_handles", ""))

        tag_labels_raw = []
        for p in split_labels(tags_raw, "|"):
            tag_labels_raw.append(p)
        # productType is comma-separated ("Bird, sale")
        for p in split_labels(ptype_raw, ","):
            tag_labels_raw.append(p)

        coll_labels_raw = []
        for p in split_labels(coll_raw, "|"):
            coll_labels_raw.append(p)
        for h in split_labels(handles_raw, "|"):
            h = h.replace("-", " ")
            coll_labels_raw.append(h)

        def norm(x):
            return re.sub(r"\s+", " ", x.lower().strip())

        tag_set, coll_set = [], []
        for p in tag_labels_raw:
            n = norm(p)
            if n:
                tag_set.append(n)
        for p in coll_labels_raw:
            n = norm(p)
            if n:
                coll_set.append(n)

        # promo filtering (count removed)
        tag_kept = [l for l in tag_set if not is_promo(l)]
        coll_kept = [l for l in coll_set if not is_promo(l)]
        promo_removed_total += (len(tag_set) + len(coll_set)) - (len(tag_kept) + len(coll_kept))

        tag_lookup = set(tag_kept)
        ordered = []
        seen = set()
        for l in tag_kept + coll_kept:
            if l not in seen:
                seen.add(l)
                ordered.append(l)
        sources = ["1.0" if l in tag_lookup else "0.5" for l in ordered]

        # --- sizes / prices / stock / live ---
        options_raw = clean_cell(row.get("options", ""))
        skus_raw = clean_cell(row.get("variant_skus", ""))
        prices_raw = clean_cell(row.get("variant_prices", ""))
        tags_for_size = clean_cell(row.get("tags", ""))

        sizes = []
        for blob in (options_raw, skus_raw, tags_for_size):
            for m in SIZE_INCH_RE.findall(blob or ""):
                try:
                    sizes.append(float(m))
                except Exception:
                    pass
        # unique sorted
        sizes = sorted(set(sizes))

        price_list = []
        for p in split_labels(prices_raw, "|"):
            # prices may also be comma separated in odd rows
            for q in p.split(","):
                q = q.strip()
                if q:
                    try:
                        price_list.append(float(q))
                    except Exception:
                        pass
        min_price = parse_float(row.get("minPrice", "") or (min(price_list) if price_list else 0))
        max_price = parse_float(row.get("maxPrice", "") or (max(price_list) if price_list else min_price))
        if price_list:
            if not min_price:
                min_price = min(price_list)
            if not max_price:
                max_price = max(price_list)
        # price per size: align option parts with price list
        if "default title" in options_raw.lower():
            opt_parts = ["default"]
        else:
            opt_parts = [p.strip() for p in options_raw.split(",") if p.strip()] or ["default"]
        if sizes and price_list:
            if len(price_list) == len(opt_parts) and len(opt_parts) == len(sizes):
                size_prices = list(price_list)
            elif len(price_list) == len(sizes):
                size_prices = list(price_list)
            elif len(price_list) == 1:
                size_prices = [price_list[0]] * len(sizes)
            else:
                # fallback: spread min..max
                size_prices = [price_list[0]] * len(sizes) if price_list else [min_price] * len(sizes)
        elif sizes:
            size_prices = [min_price or max_price] * len(sizes)
        else:
            size_prices = []

        stock = parse_int(row.get("totalInventory", "0"), 0)
        status = clean_cell(row.get("status", ""))
        live = (status.upper() == "ACTIVE") and (stock > 0)

        records.append({
            "id": clean_cell(row.get("id", "")),
            "title": clean_cell(row.get("title", "")),
            "handle": clean_cell(row.get("handle", "")),
            "productType": ptype_raw,
            "status": status,
            "live": live,
            "stock": stock,
            "minPrice": min_price,
            "maxPrice": max_price,
            "currency": clean_cell(row.get("currency", "")),
            "totalInventory": stock,
            "sizes_inch": "|".join([str(int(s) if float(s).is_integer() else s) for s in sizes]),
            "price_by_size": "|".join([str(int(p) if float(p).is_integer() else p) for p in size_prices]),
            "labels": "|".join(ordered),
            "label_sources": "|".join(sources),
            "n_labels": len(ordered),
            "tags": tags_raw,
            "collections": coll_raw,
            "image_url": clean_cell(row.get("image_url", "")),
        })

    cdf = pd.DataFrame(records)
    # --- remove duplicate titles (case-insensitive exact) ---
    cdf["_tkey"] = cdf["title"].str.strip().str.lower()
    before_dedupe = len(cdf)
    # keep row with highest stock, then first
    cdf = cdf.sort_values(by=["stock", "title"], ascending=[False, True])
    dup_mask = cdf.duplicated(subset=["_tkey"], keep="first")
    dropped_dupes = cdf[dup_mask].copy()
    cdf = cdf[~dup_mask].copy().drop(columns=["_tkey"])
    cdf = cdf.sort_index() if False else cdf.sort_values(by=["title"]).reset_index(drop=True)

    # --- possible duplicates: same design labels, different titles ---
    dup_design_rows = []
    if len(cdf):
        grp = cdf.groupby("labels")
        for key, g in grp:
            if len(g) > 1 and key.strip() != "":
                dup_design_rows.append({
                    "design_labels": key,
                    "count": len(g),
                    "titles": " || ".join(g["title"].tolist()),
                    "ids": "|".join(g["id"].tolist()),
                })
    dup_design_df = pd.DataFrame(dup_design_rows).sort_values(by=["count", "design_labels"], ascending=[False, True]) if dup_design_rows else pd.DataFrame(columns=["design_labels", "count", "titles", "ids"])

    out_clean = os.path.join(BASE, "data", "products_clean.csv")
    out_dupes = os.path.join(BASE, "data", "products_duplicates.csv")
    os.makedirs(os.path.dirname(out_clean), exist_ok=True)
    # drop helper col n_labels? keep it, useful for engine
    cdf.to_csv(out_clean, index=False, encoding="utf-8")
    dup_design_df.to_csv(out_dupes, index=False, encoding="utf-8")

    # --- data-quality report ---
    n_live = int(cdf["live"].sum()) if len(cdf) else 0
    missing_tags = int((cdf["tags"] == "").sum()) if len(cdf) else 0
    missing_coll = int((cdf["collections"] == "").sum()) if len(cdf) else 0
    no_labels = int((cdf["labels"] == "").sum()) if len(cdf) else 0
    no_sizes = int((cdf["sizes_inch"] == "").sum()) if len(cdf) else 0
    avg_labels = float(cdf["n_labels"].mean()) if len(cdf) else 0.0
    print("=== CLEAN REPORT ===")
    print(f"input file: {inp}")
    print(f"rows in: {total_in}")
    print(f"dropped custom/service (title has 'custom' or 'additional price'): {len(dropped_custom)}")
    if len(dropped_custom):
        print("  dropped titles: " + ", ".join(dropped_custom['title'].astype(str).tolist()[:10]) + (" ..." if len(dropped_custom) > 10 else ""))
    print(f"duplicate titles removed: {len(dropped_dupes)}")
    if len(dropped_dupes):
        print("  dupe titles: " + ", ".join(dropped_dupes['title'].astype(str).tolist()[:10]) + (" ..." if len(dropped_dupes) > 10 else ""))
    print(f"rows out (products_clean.csv): {len(cdf)}")
    print(f"live (ACTIVE + in stock): {n_live} ({(100.0*n_live/len(cdf) if len(cdf) else 0):.1f}%)")
    print(f"missing tags: {missing_tags}, missing collections: {missing_coll}, no design labels: {no_labels}, no parsed sizes: {no_sizes}")
    print(f"avg labels per product: {avg_labels:.2f}")
    print(f"promo labels removed (total): {promo_removed_total}")
    print(f"possible duplicate designs (same labels, diff titles): {len(dup_design_df)} groups -> data/products_duplicates.csv")
    if len(dup_design_df):
        print(dup_design_df.head(10)[["count", "titles"]].to_string(index=False))
    print(f"saved: {out_clean}")
    print(f"saved: {out_dupes}")


if __name__ == "__main__":
    main()
