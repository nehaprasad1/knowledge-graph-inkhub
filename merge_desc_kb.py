"""Merge description-mined candidates into wiki.csv, then rebuild the KB.

Appends curated terms (with type/theme/meaning from build_wiki rules) to
wiki.csv and reruns build_knowledge_base.py. Skips anything already present.
"""
import os
import re
import sys

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import build_wiki as W

WIKI = os.path.join(BASE, "wiki.csv")
CAND = os.path.join(BASE, "kb", "description_candidates.csv")
CLEAN = os.path.join(BASE, "data", "products_clean.csv")

# term -> pipe-separated synonyms to store in wiki same_as
CURATED = {
    "vibe": "vibes", "inner": "", "divine": "", "potential": "",
    "mental": "", "lover": "lovers", "delicate": "", "beginnings": "",
    "numbers": "", "humor": "", "sacred": "", "reminder": "",
    "chaos": "", "geometry": "", "emblem": "", "mythical": "",
    "street": "", "wellness": "", "burning": "", "creature": "",
    "script": "", "emotion": "", "message": "", "mood": "",
    "intense": "", "hindi": "", "breathe": "", "knight": "",
    "alpha": "", "latin": "", "courage": "", "clarity": "",
    "embrace": "", "timeless": "", "eternal": "", "fierce": "",
    "grace": "", "tribute": "", "quiet": "", "light": "",
}

WORD_RE = re.compile(r"[a-z0-9\u0900-\u097f]+")


def clean_text(s):
    s = re.sub(r"<[^>]+>", " ", str(s)).lower()
    return re.sub(r"\s+", " ", s).strip()


def split_list(cell):
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    return [p.strip() for p in str(cell).split("|") if p.strip()]


def main():
    wiki = pd.read_csv(WIKI, dtype=str, keep_default_na=False).fillna("")
    have = {str(x).strip().lower() for x in wiki["label"].tolist()}
    cand = pd.read_csv(CAND)
    cdf = {str(r["candidate"]): (r["n_products"], str(r.get("examples", "")))
           for _, r in cand.iterrows()}

    clean = pd.read_csv(CLEAN, usecols=["title", "tags"])
    desc = pd.read_csv(os.path.join(BASE, "data", "allProductDescription.csv"),
                       usecols=["title", "description"])
    desc["cleaned"] = desc["description"].fillna("").map(clean_text)
    titles = desc["title"].fillna("").astype(str).tolist()
    texts = desc["cleaned"].tolist()

    # tag pool per product for `related`
    tag_lists = [split_list(t) for t in clean["tags"].fillna("")]
    titles_clean = clean["title"].fillna("").astype(str).tolist()

    added = []
    for term, same_as in CURATED.items():
        if term in have:
            print(f"skip (already in wiki): {term}")
            continue
        typ, theme = W.classify(term)
        # related: top co-tags among products whose description has the term
        holders = [i for i, t in enumerate(texts)
                   if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", t)]
        co = {}
        for i in holders:
            for t in tag_lists[i] if i < len(tag_lists) else []:
                tl = t.strip().lower()
                if tl and tl != term:
                    co[tl] = co.get(tl, 0) + 1
        rels = [w for w, _ in sorted(co.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]
        meaning = W.meaning_for(term, typ, theme, rels)
        n_prod, ex = cdf.get(term, (len(holders), ""))
        if not ex:
            ex = ", ".join(titles[i] for i in holders[:4])
        added.append({
            "label": term,
            "meaning": meaning,
            "type": typ,
            "theme": theme,
            "same_as": same_as,
            "hindi": W.HINDI.get(term.lower(), ""),
            "related": "|".join(rels),
            "count": int(n_prod),
            "examples": ex,
            "notes": "from descriptions",
        })
    if added:
        wiki = pd.concat([wiki, pd.DataFrame(added)], ignore_index=True)
        wiki.to_csv(WIKI, index=False)
    print(f"wiki rows: {len(wiki)} (+{len(added)})")
    for a in added:
        print(f"  {a['label']} | {a['type']} | {a['theme'] or '-'} | "
              f"n={a['count']} | same_as={a['same_as'] or '-'}")


if __name__ == "__main__":
    main()
