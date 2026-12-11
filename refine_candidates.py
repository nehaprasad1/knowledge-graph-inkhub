"""Refine description candidates: keep those also used as product tags.

Efficient version: builds a tag word index once (no per-pair regex).
A word frequent in descriptions AND applied as a human tag is a strong KB
candidate. Writes kb/description_candidates.csv ranked by tag usage.
"""
import os
import re

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
CAND = os.path.join(BASE, "kb", "description_candidates.csv")
CLEAN = os.path.join(BASE, "data", "products_clean.csv")

JUNK_FRAGMENTS = {"doesn", "don", "isn", "wasn", "aren", "weren", "couldn",
                  "wouldn", "shouldn", "hasn", "haven", "didn", "won", "ll",
                  "re", "ve", "t", "s", "m", "d"}


def split_list(cell):
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    return [p.strip().lower() for p in str(cell).split("|") if p.strip()]


def main():
    cand = pd.read_csv(CAND)
    print(f"loaded {len(cand)} raw candidates")
    clean = pd.read_csv(CLEAN, usecols=["handle", "tags"])

    # per-product tag blobs + word index (product counts, not raw counts)
    blobs, word_prod, word_extag = [], {}, {}
    for _, r in clean.iterrows():
        tags = split_list(r["tags"])
        blob = " | ".join(tags)
        blobs.append(blob)
        seen = set()
        for t in tags:
            for w in re.findall(r"[a-z\u0900-\u097f]+", t):
                if w not in seen:
                    seen.add(w)
                    word_prod[w] = word_prod.get(w, 0) + 1
                    word_extag.setdefault(w, []).append(t)

    tag_n, tag_ex = {}, {}
    for c in cand["candidate"].astype(str):
        if " " in c:  # phrase: substring over product blobs
            n, ex = 0, []
            for b in blobs:
                if c in b:
                    n += 1
                    if len(ex) < 4:
                        for t in b.split(" | "):
                            if c in t and t not in ex and len(ex) < 4:
                                ex.append(t)
            tag_n[c], tag_ex[c] = n, ", ".join(ex)
        else:  # word: index lookup
            tag_n[c] = word_prod.get(c, 0)
            tag_ex[c] = ", ".join(sorted(set(word_extag.get(c, [])))[:4])

    cand["tag_products"] = cand["candidate"].map(lambda c: tag_n.get(c, 0))
    cand["tag_examples"] = cand["candidate"].map(lambda c: tag_ex.get(c, ""))
    cand = cand[~cand["candidate"].isin(JUNK_FRAGMENTS)]
    strong = cand[cand["tag_products"] >= 2].copy().sort_values(
        by=["tag_products", "n_products"], ascending=[False, False])
    strong.to_csv(CAND, index=False)
    print(f"candidates with >=2 tagged products: {len(strong)} "
          f"({int((strong['kind'] == 'word').sum())} words, "
          f"{int((strong['kind'] == 'phrase').sum())} phrases)")
    print(strong.head(70).to_string())


if __name__ == "__main__":
    main()
