"""Suggest tags and collections for every product.

Reads product descriptions (column "description" in data/allProductDescription.csv),
existing tags/collections (data/products_clean.csv) and kb/knowledge_base.csv
(only status approved/new). Does not modify any product data.

Methods:
  1. KB match on cleaned title + description (exact 1.0 / fuzzy 0.8 / parent 0.5).
  2. Neighbour vote via TF-IDF (1-2 grams, english stop words) + cosine,
     10 most similar products, tags/collections held by >= 40% of neighbours.
  3. Combine: final = max + 0.2 if both methods agree (capped at 1.0).

Only pandas, numpy and scikit-learn (plus the Python standard library).
"""

import os
import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DESC_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "allProductDescription.csv")
CLEAN_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "products_clean.csv")
KB_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kb", "knowledge_base.csv")
OUT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "suggested_tags.csv")

N_NEIGHBOURS = 10
MIN_SHARE = 0.4
FUZZY_CUTOFF = 0.85
TOP_N = 8
TOP_NEW = 5

# ---- KB EDITS (user-approved) ----
# 1. junk marketing/design vocab -> ignore (they match sales copy, not designs)
JUNK_ROWS = ["pain", "alternative", "real", "style", "connection", "magic",
             "realistic", "aesthetic", "minimal", "minimalist", "detailed",
             "bold", "modern", "elegant", "artistic"]
# 2. bird: keep subject row, add a collection row so BIRD/FEATHER become
#    browsable simplified collections alongside ANIMAL
BIRD_COLLECTION = {"term": "bird", "group": "collection", "parent": "animal",
                   "synonyms": "birds", "hindi": "", "variants": "feather|feathers",
                   "count": 37, "status": "new", "note": "collection row for browsable BIRD collection"}
# Marketing boilerplate: strip BEFORE any matching (duplicate safety net —
# primary fix is the JUNK_KB_TERMS exclusion in load_kb).
# ("real", "style", "alternative", "no pain...") never fire from the sales pitch.
BOILERPLATE_PATTERNS = [
    r"why choose inkhub.*",
    r"hyper.?realistic design.*",
    r"long.?lasting.?waterproof.*",
    r"skin.?friendly.?organic.*",
    r"made using safe.*",
    r"no pain.?no needles?.*",
    r"a painless tattoo alternative.*",
    r"no pain.?no commitment.?just style.*",
    r"celebrate your bond without permanence.*",
    r"stays visible for up to.*",
    r"looks like real ink.*",
    r"zero commitment.*",
]
BOILERPLATE_RE = re.compile("|".join(f"(?:{p})" for p in BOILERPLATE_PATTERNS),
                            re.IGNORECASE | re.DOTALL)


def strip_boilerplate(s):
    return BOILERPLATE_RE.sub(" ", str(s or "")).strip()
JUNK_KB_TERMS = {
    # pure marketing/design boilerplate that matches sales copy, never a design
    "pain", "alternative", "real", "style", "connection", "magic", "realistic",
    "aesthetic", "minimal", "minimalist", "detailed", "bold", "modern",
    "elegant", "artistic", "realism", "minimalism", "realistic design",
    "genuine", "premium", "authentic", "classic", "trendy", "stylish",
    "creative", "unique", "special", "perfect", "beautiful", "awesome",
}
NOVEL_BLOCK = {
    "tattoo", "tattoos", "ink", "inkhub", "semi", "permanent", "design",
    "designs", "collection", "brand", "india", "price", "shipping",
    "delivery", "order", "buy", "get", "free", "sale", "offer", "pack",
    "packs", "bundle", "bundles", "preorder", "bogo", "new", "arrivals",
    "trending", "best", "top", "selling", "sellers", "deal", "deals",
    "discount", "cod", "prepaid", "waterproof", "sweatproof", "style",
    "stylish", "wear", "care", "skin", "pain", "commitment",
    # measurements (sizes live in the size group, not as novel tags)
    "inch", "inches", "size", "sizes", "sized", "cm", "cms", "mm",
}

# Collections that are promo/offer buckets, never suggested.
PROMO_PATTERNS = [
    r"\bbogo\b",
    r"\bon sale\b",
    r"\bsale\b",
    r"\bnew\b",
    r"trending",
    r"top.?selling",
    r"best.?sell",
    r"products?\s+(above|below)",
    r"\boffer\b",
    r"\bbuy\b",
    r"\bget\b",
    r"\bfree\b",
    r"b1g1",
    r"black friday",
    r"\bpacks?\b",
    r"\bpack\b",
    r"bundle",
    r"pre.?order",
    r"\brecent",
    r"this week",
    r"christmas",
    r"halloween",
    r"\bipl\b",
    r"influencer",
    r"high ink vibes",
    r"\bcustom\b",
]
PROMO_RE = re.compile("|".join(f"(?:{p})" for p in PROMO_PATTERNS), re.IGNORECASE)

WORD_RE = re.compile(r"[a-z0-9\u0900-\u097f]+")
WS_RE = re.compile(r"\s+")


def clean_text(s):
    """Lowercase and strip HTML, matching the spec."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = str(s)
    s = re.sub(r"<[^>]+>", " ", s)  # strip HTML
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_aliases(cell):
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    parts = re.split(r"[|;,]", str(cell))
    return [p.strip().lower() for p in parts if p.strip()]


def split_list(cell):
    """Split existing tags / collections on '|'."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    return [p.strip() for p in str(cell).split("|") if p.strip()]


def norm(s):
    return str(s).strip().lower()


def is_promo_collection(name):
    return bool(PROMO_RE.search(str(name)))


def load_kb(path):
    kb = pd.read_csv(path)
    kb["status"] = kb["status"].astype(str).str.strip().str.lower()
    kb["group"] = kb["group"].astype(str).str.strip().str.lower()
    kb = kb[kb["status"].isin(["approved", "new"])].copy()
    # hard-exclude generic marketing/design vocab even if KB still says "new":
    # these describe the sales pitch, not the tattoo design
    kb = kb[~kb["term"].astype(str).str.strip().str.lower().isin(JUNK_KB_TERMS)].copy()
    # group junk: adjectives that only ever describe quality/style of the photo/copy
    kb = kb[~((kb["group"] == "mood") & (kb["parent"] == "") &
              kb["term"].astype(str).str.strip().str.lower().isin(
                  {"bold", "modern", "elegant", "minimal", "minimalist", "detailed", "realistic", "aesthetic"}))].copy()
    entries = []
    for _, row in kb.iterrows():
        term = str(row["term"]).strip()
        if not term or term.lower() == "nan":
            continue
        aliases = [term.lower()]
        for col in ("synonyms", "hindi", "variants"):
            aliases.extend(split_aliases(row.get(col, np.nan)))
        # de-dup, drop empties
        seen, uniq = set(), []
        for a in aliases:
            if a and a not in seen:
                seen.add(a)
                uniq.append(a)
        parent = row.get("parent", np.nan)
        parent = "" if (parent is None or (isinstance(parent, float) and np.isnan(parent))) else str(parent).strip()
        entries.append({"term": term, "term_norm": norm(term),
                        "aliases": uniq, "parent": parent,
                        "parent_norm": norm(parent) if parent else ""})
    return entries


def kb_match(cleaned, words_set, buckets, entries, negated):
    """Return {term_norm: (score, evidence_alias)} for one product."""
    out = {}

    def record(term_norm, score, evidence):
        if term_norm in out and out[term_norm][0] >= score:
            return
        out[term_norm] = (score, evidence)

    for e in entries:
        term_norm = e["term_norm"]
        if term_norm in negated:
            continue  # appears in a "no X" / "X-free" context: never suggest
        hit_exact, hit_fuzzy, fuzzy_ev = False, False, ""
        for alias in e["aliases"]:
            if not alias:
                continue
            # whole word/phrase exact match
            if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", cleaned):
                hit_exact = True
                record(term_norm, 1.0, alias)
                break
        if hit_exact:
            continue
        for alias in e["aliases"]:
            if not alias or " " in alias.strip():
                continue  # phrases: exact only
            a = alias.strip()
            if len(a) <= 4:
                continue  # fuzzy only for words longer than 4 letters
            cands = buckets.get(a[0], ())
            for w in cands:
                if abs(len(w) - len(a)) > 2:
                    continue
                if SequenceMatcher(None, a, w).ratio() >= FUZZY_CUTOFF:
                    hit_fuzzy = True
                    fuzzy_ev = a
                    break
            if hit_fuzzy:
                break
        if hit_fuzzy and term_norm not in out:
            record(term_norm, 0.8, fuzzy_ev)
    return out


def main():
    desc = pd.read_csv(DESC_CSV)
    # actual description column in this CSV is "description"
    desc_col = "description" if "description" in desc.columns else None
    if desc_col is None:
        for c in ("description_text", "descriptionHtml", "description_html"):
            if c in desc.columns:
                desc_col = c
                break
    if desc_col is None:
        raise KeyError(f"No description column found in {DESC_CSV}: {list(desc.columns)}")

    clean = pd.read_csv(CLEAN_CSV)
    kb_entries = load_kb(KB_CSV)
    kb_terms = {e["term_norm"]: e["term"] for e in kb_entries}

    # join existing tags/collections onto every described product (left on handle)
    tag_map, coll_map = {}, {}
    for _, r in clean.iterrows():
        tag_map[norm(r.get("handle", ""))] = r.get("tags", "")
        coll_map[norm(r.get("handle", ""))] = r.get("collections", "")
    prod = desc.copy()
    prod["existing_tags_raw"] = prod["handle"].map(
        lambda h: tag_map.get(norm(h), ""))
    prod["existing_colls_raw"] = prod["handle"].map(
        lambda h: coll_map.get(norm(h), ""))
    # fall back to NaN -> ""
    prod["existing_tags_raw"] = prod["existing_tags_raw"].fillna("")
    prod["existing_colls_raw"] = prod["existing_colls_raw"].fillna("")

    prod["cleaned"] = (prod["title"].fillna("").astype(str) + " "
                       + prod[desc_col].fillna("").astype(str)).map(clean_text)
    # strip sales boilerplate BEFORE matching (kills "real/style/no pain" false hits)
    prod["cleaned"] = prod["cleaned"].map(strip_boilerplate)
    # negated terms: "no pain", "pain-free", "without X", "zero commitment" ...
    NEG_RE = re.compile(
        r"\bno\s+([a-z]{3,})\b|\b([a-z]{3,})[\s-]*free\b|\bwithout\s+([a-z]{3,})\b|\bzero\s+([a-z]{3,})\b",
        re.IGNORECASE)
    prod["negated"] = prod["cleaned"].map(
        lambda t: {g.lower() for m in NEG_RE.finditer(t or "") for g in m.groups() if g})
    # full set of collections that already exist (original casing kept)
    coll_display = {}
    for v in clean["collections"].fillna(""):
        for c in split_list(v):
            key = norm(c)
            if key and key not in coll_display:
                coll_display[key] = c
    coll_norm_set = set(coll_display)
    good_coll_set = {c for c in coll_norm_set if not is_promo_collection(coll_display[c])}

    # ---- method 1: KB match ----
    kb_hits, kb_evidences, kb_coll_hits = [], [], []
    for txt, neg in zip(prod["cleaned"], prod["negated"]):
        words = WORD_RE.findall(txt)
        wset = set(words)
        buckets = {}
        for w in wset:
            if len(w) > 4:
                buckets.setdefault(w[0], []).append(w)
        hits = kb_match(txt, wset, buckets, kb_entries, neg)
        # add parent themes at 0.5
        extra = {}
        for e in kb_entries:
            if e["term_norm"] in hits and e["parent_norm"]:
                p = e["parent_norm"]
                if p in kb_terms and p not in hits and p not in extra:
                    extra[p] = (0.5, e["parent"].lower())
        hits = dict(hits)
        hits.update(extra)
        kb_hits.append(hits)
        kb_evidences.append(hits)
        # KB terms that are also real (non-promo) collection names -> KB collection votes
        ch = {t: s for t, (s, _) in hits.items()
              if t in good_coll_set}
        kb_coll_hits.append(ch)

    # ---- method 2: neighbour vote (TF-IDF 1-2 grams, english stops) ----
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    X = vec.fit_transform(prod["cleaned"])
    sim = cosine_similarity(X)
    np.fill_diagonal(sim, -1.0)
    order = np.argsort(-sim, axis=1)[:, :N_NEIGHBOURS]

    tags_list = [split_list(t) for t in prod["existing_tags_raw"]]
    tags_norm = [[norm(t) for t in tl] for tl in tags_list]
    colls_list = [split_list(c) for c in prod["existing_colls_raw"]]
    colls_norm = [[norm(c) for c in cl] for cl in colls_list]
    # display form for neighbour tags: most common raw form corpus-wide
    tag_display = {}
    for tl in tags_list:
        for t in tl:
            if norm(t) not in tag_display:
                tag_display[norm(t)] = t
    # full existing tag vocabulary ("our tag collection") for novelty filter
    existing_tag_norms = set(tag_display)

    nb_tag_scores, nb_coll_scores = [], []
    for i in range(len(prod)):
        idx = order[i]
        have_tags = set(tags_norm[i])
        have_colls = set(colls_norm[i])
        t_counts, c_counts = {}, {}
        for j in idx:
            for t in set(tags_norm[j]):
                # only approved/new KB terms may be suggested as tags
                if t and t in kb_terms and t not in have_tags:
                    t_counts[t] = t_counts.get(t, 0) + 1
            for c in set(colls_norm[j]):
                if c and c in good_coll_set and c not in have_colls:
                    c_counts[c] = c_counts.get(c, 0) + 1
        t_scores = {t: n / N_NEIGHBOURS for t, n in t_counts.items()
                    if n / N_NEIGHBOURS >= MIN_SHARE}
        c_scores = {c: n / N_NEIGHBOURS for c, n in c_counts.items()
                    if n / N_NEIGHBOURS >= MIN_SHARE}
        nb_tag_scores.append(t_scores)
        nb_coll_scores.append(c_scores)

    # ---- method 3: novel tags from description (open vocabulary) ----
    # top TF-IDF terms of this product that are neither KB terms nor
    # existing tags anywhere -> genuinely new generated tags
    feat = vec.get_feature_names_out()
    X_csr = X.tocsr()
    row_max = np.asarray(X.max(axis=1).todense()).ravel()
    novel_scores = []
    for i in range(len(prod)):
        if row_max[i] <= 0:
            novel_scores.append({})
            continue
        row = X_csr[i].toarray().ravel() / row_max[i]
        order = np.argsort(-row, kind="stable")
        picked = {}
        picked_stems = set()
        for j in order:
            if len(picked) >= TOP_NEW or row[j] <= 0:
                break
            cand = str(feat[j])
            parts = cand.split()
            if len(parts) != 1:
                continue  # unigrams only
            if cand in kb_terms or cand in coll_norm_set:
                continue
            if cand in existing_tag_norms:
                continue
            # singular/plural fold per word: "names" == KB "names"? no ->
            # == existing "name". also skips stem repeats already picked
            def _sing(w):
                return w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w
            stem = _sing(cand)
            if stem in picked_stems:
                continue
            if stem != cand and (stem in kb_terms or stem in existing_tag_norms
                                 or stem in coll_norm_set):
                continue
            if cand in NOVEL_BLOCK or cand.isdigit():
                continue
            if len(cand) <= 3:
                continue
            picked[cand] = round(float(row[j]), 2)
            picked_stems.add(stem)
        novel_scores.append(picked)
    rows = []
    for i, r in prod.iterrows():
        have_tags = set(tags_norm[i])
        have_colls = set(colls_norm[i])
        kb = {t: s for t, (s, _) in kb_hits[i].items()
              if t in kb_terms and t not in have_tags}
        nb_t = nb_tag_scores[i]
        final_tags = {}
        for t in set(kb) | set(nb_t):
            s = max(kb.get(t, 0), nb_t.get(t, 0))
            if t in kb and t in nb_t:
                s = min(1.0, s + 0.2)
            final_tags[t] = s
        kb_c = {c: s for c, s in kb_coll_hits[i].items() if c not in have_colls}
        nb_c = nb_coll_scores[i]
        final_colls = {}
        for c in set(kb_c) | set(nb_c):
            s = max(kb_c.get(c, 0), nb_c.get(c, 0))
            if c in kb_c and c in nb_c:
                s = min(1.0, s + 0.2)
            final_colls[c] = s

        top_tags = sorted(final_tags.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_N]
        # suggested collections: >= 0.60, but if that leaves the product with
        # nothing, fall back to >= 0.50 so every product shows something
        strong = {c: s for c, s in final_colls.items() if s >= 0.60}
        pool = strong if strong else {c: s for c, s in final_colls.items() if s >= 0.50}
        top_colls = sorted(pool.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_N]
        sug_tags = " | ".join(f"{kb_terms.get(t, t)} ({s:.2f})" for t, s in top_tags)
        sug_colls = " | ".join(f"{coll_display.get(c, c)} ({s:.2f})" for c, s in top_colls)
        novel = sorted(novel_scores[i].items(), key=lambda kv: (-kv[1], kv[0]))
        sug_novel = " | ".join(f"{t} ({s:.2f})" for t, s in novel)

        best = 0.0
        if top_tags:
            best = max(best, top_tags[0][1])
        if top_colls:
            best = max(best, top_colls[0][1])
        confidence = "high" if best >= 0.9 else ("medium" if best >= 0.6 else "low")

        evid = [ev for _, (s, ev) in sorted(kb_hits[i].items()) if s >= 0.8][:3]
        parts = []
        if evid:
            parts.append("description: " + ", ".join(f"'{e}'" for e in evid))
        agree = 0
        if top_tags:
            t0 = top_tags[0][0]
            agree = max(agree, int(round(nb_t.get(t0, 0) * N_NEIGHBOURS)))
        if top_colls:
            c0 = top_colls[0][0]
            agree = max(agree, int(round(nb_c.get(c0, 0) * N_NEIGHBOURS)))
        if agree:
            parts.append(f"{agree}/{N_NEIGHBOURS} similar products")
        if novel:
            parts.append("novel from description: " + ", ".join(f"'{t}'" for t, _ in novel[:2]))
        reason = "; ".join(parts) if parts else "no KB match or neighbour consensus"

        rows.append({
            "handle": r["handle"],
            "title": r["title"],
            "current_tags": r["existing_tags_raw"] if str(r["existing_tags_raw"]) != "nan" else "",
            "suggested_tags": sug_tags,
            "suggested_collections": sug_colls,
            "new_generated_tags": sug_novel,
            "confidence": confidence,
            "_best": round(float(best), 2),
            "reason": reason,
        })

    out = pd.DataFrame(rows, columns=["handle", "title", "current_tags",
                                      "suggested_tags", "suggested_collections",
                                      "new_generated_tags",
                                      "confidence", "reason"])
    out.to_csv(OUT_CSV, index=False)

    # ---- report ----
    best_scores = pd.Series([rr["_best"] for rr in rows])
    n_high = int(sum(1 for rr in rows if rr["confidence"] == "high"))
    print(f"products processed: {len(rows)}")
    print(f"products with at least one high-confidence suggestion: {n_high}")
    no_tag = [rr for rr in rows if not str(rr["current_tags"]).strip()]
    print(f"products with no design tags: {len(no_tag)}")
    for rr in no_tag:
        print(f"  - {rr['handle']} | {rr['title']}")
        print(f"    tags: {rr['suggested_tags'] or '(none)'}")
        print(f"    collections: {rr['suggested_collections'] or '(none)'} "
              f"[{rr['confidence']}] {rr['reason']}")
    print("5 sample rows:")
    sample = out[out["suggested_tags"].ne("") | out["suggested_collections"].ne("")].head(5)
    for _, s in sample.iterrows():
        print(f"  - {s['handle']} | {s['title']} [{s['confidence']}]")
        print(f"    tags: {s['suggested_tags'] or '(none)'}")
        print(f"    collections: {s['suggested_collections'] or '(none)'}")
        print(f"    reason: {s['reason']}")


if __name__ == "__main__":
    main()
