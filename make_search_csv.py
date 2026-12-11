"""Build out/search_products.csv — one row per product.

Reuses data/products_clean.csv, kb/knowledge_base.csv and out/ engine outputs.
Does NOT re-run clean.py / build_engine.py (they already exist).
"""
import os
import pandas as pd
import json

BASE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(BASE, "data", "products_clean.csv")
KB_PATH = os.path.join(BASE, "kb", "knowledge_base.csv")
CAT_PATH = os.path.join(BASE, "out", "categories.csv")
SIM_PATH = os.path.join(BASE, "out", "similar.csv")
INDEX_PATH = os.path.join(BASE, "out", "search_index.json")
OUT = os.path.join(BASE, "out", "search_products.csv")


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


def main():
    for p in (CLEAN, KB_PATH, CAT_PATH, SIM_PATH, INDEX_PATH):
        if not os.path.exists(p):
            print(f"ERROR: missing {p}")
            return
    df = pd.read_csv(CLEAN, dtype=str, keep_default_na=False).fillna("")
    cat = pd.read_csv(CAT_PATH, dtype=str, keep_default_na=False).fillna("")
    sim = pd.read_csv(SIM_PATH, dtype=str, keep_default_na=False).fillna("")
    kb = pd.read_csv(KB_PATH, dtype=str, keep_default_na=False).fillna("")
    with open(INDEX_PATH, encoding="utf-8") as f:
        index = json.load(f)

    # KB expansion: term -> synonyms+hindi+variants (skip ignore)
    kb_exp = {}
    for _, r in kb.iterrows():
        if str(r.get("status", "")).strip().lower() == "ignore":
            continue
        term = str(r.get("term", "")).strip().lower()
        if not term:
            continue
        extra = []
        for col in ("synonyms", "hindi", "variants"):
            for a in str(r.get(col, "") or "").split("|"):
                a = a.strip().lower()
                if a and a.lower() != "nan":
                    extra.append(a)
        kb_exp[term] = extra

    # id -> handle / image / prices
    id2handle = {}
    for _, r in df.iterrows():
        id2handle[clean_cell(r.get("id", ""))] = clean_cell(r.get("handle", ""))
    # also fill from index in case
    for p in index.get("products", []):
        if p.get("id") and p.get("handle"):
            id2handle.setdefault(str(p["id"]), str(p["handle"]))

    cat_by_id = {}
    for _, r in cat.iterrows():
        cat_by_id[clean_cell(r.get("id", ""))] = (
            clean_cell(r.get("main_theme", "")),
            clean_cell(r.get("all_themes", "")),
        )

    vec_by_id = {}
    for p in index.get("products", []):
        vec_by_id[str(p.get("id", ""))] = dict(p.get("vector", {}) or {})

    # similar lookup: source id -> [(handle, score)] ordered by rank
    sim_by_id = {}
    if len(sim):
        sim["_rankn"] = pd.to_numeric(sim["rank"], errors="coerce").fillna(999)
        sim = sim.sort_values(by=["id", "_rankn"])
        for _, r in sim.iterrows():
            sid = clean_cell(r.get("id", ""))
            rid = clean_cell(r.get("rec_id", ""))
            score = clean_cell(r.get("score", ""))
            rhandle = id2handle.get(rid, "")
            sim_by_id.setdefault(sid, []).append((rhandle, score))

    rows = []
    for _, r in df.iterrows():
        pid = clean_cell(r.get("id", ""))
        handle = clean_cell(r.get("handle", ""))
        title = clean_cell(r.get("title", ""))
        image_url = clean_cell(r.get("image_url", ""))
        price_min = clean_cell(r.get("minPrice", ""))
        price_max = clean_cell(r.get("maxPrice", ""))
        currency = clean_cell(r.get("currency", ""))
        sizes = clean_cell(r.get("sizes_inch", ""))
        live = clean_cell(r.get("live", ""))
        main_theme, themes = cat_by_id.get(pid, ("", ""))

        vec = vec_by_id.get(pid, {})
        # weighted_terms: highest first, 3 decimals
        wt = sorted(vec.items(), key=lambda kv: kv[1], reverse=True)
        weighted_terms = "|".join([f"{t}:{round(float(w), 3):.3f}" for t, w in wt])

        # search_terms: every vector term + synonyms/hindi/variants
        st = set()
        for t in vec:
            t = str(t).strip().lower()
            if not t or t == "nan":
                continue
            st.add(t)
            for a in kb_exp.get(t, []):
                if a and a != "nan":
                    st.add(a)
        search_terms = "|".join(sorted(st))

        sims = sim_by_id.get(pid, [])[:10]
        similar_handles = "|".join([h for h, _ in sims])
        similar_scores = "|".join([s for _, s in sims])

        rows.append({
            "handle": handle, "title": title, "image_url": image_url,
            "price_min": price_min, "price_max": price_max, "currency": currency,
            "sizes": sizes, "live": live, "main_theme": main_theme, "themes": themes,
            "search_terms": search_terms, "weighted_terms": weighted_terms,
            "similar_handles": similar_handles, "similar_scores": similar_scores,
        })

    out_df = pd.DataFrame(rows, columns=[
        "handle", "title", "image_url", "price_min", "price_max", "currency",
        "sizes", "live", "main_theme", "themes", "search_terms",
        "weighted_terms", "similar_handles", "similar_scores",
    ])
    # guarantee no "nan" cells
    for c in out_df.columns:
        out_df[c] = out_df[c].fillna("").astype(str).str.strip()
        out_df[c] = out_df[c].apply(lambda s: "" if s.lower() == "nan" else s)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out_df.to_csv(OUT, index=False, encoding="utf-8")

    # checks
    n = len(out_df)
    no_sim = int((out_df["similar_handles"] == "").sum())
    # no "nan" anywhere (case-insensitive whole-cell or substring?)
    nan_cells = 0
    for c in out_df.columns:
        nan_cells += int((out_df[c].str.lower() == "nan").sum())
        nan_cells += int(out_df[c].str.contains(r"\|nan(\||$)", case=False, regex=True, na=False).sum())
    live_mask = out_df["live"].str.lower() == "true"
    live_no_terms = int(((live_mask) & (out_df["search_terms"] == "")).sum())
    print(f"rows: {n} (one per product, clean has {len(df)})")
    print(f"products with no similar products: {no_sim}")
    print(f"cells containing 'nan': {nan_cells}")
    print(f"live products with empty search_terms: {live_no_terms} / {int(live_mask.sum())}")
    print(f"saved: {OUT}")
    print("--- 3 sample rows ---")
    print(out_df.sample(3, random_state=7).to_string(index=False))


if __name__ == "__main__":
    main()
