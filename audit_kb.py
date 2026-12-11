"""Audit wiki.csv and kb/knowledge_base.csv for correctness."""
import re
import pandas as pd

w = pd.read_csv("wiki.csv", dtype=str, keep_default_na=False).fillna("")
k = pd.read_csv("kb/knowledge_base.csv", dtype=str, keep_default_na=False).fillna("")
for df in (w, k):
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip()
        df[c] = df[c].apply(lambda s: "" if s.lower() == "nan" else s)

print(f"wiki rows: {len(w)} | kb rows: {len(k)}")
print("== KB status =="); print(k["status"].value_counts().to_string())
print("== KB groups =="); print(k["group"].value_counts().to_string())
print("== wiki types =="); print(w["type"].value_counts().to_string())

print("\n-- 1. empty terms --")
print("wiki empty labels:", int((w['label'] == "").sum()),
      "| kb empty terms:", int((k['term'] == "").sum()))
print("-- 2. duplicate terms --")
print("wiki dup labels:", w["label"][w["label"].duplicated()].tolist()[:10])
print("kb dup terms:", k["term"][k["term"].duplicated()].tolist()[:10])
print("-- 3. bad statuses/groups --")
print("kb bad status:", k[~k["status"].isin(["approved", "new", "ignore"])]["term"].tolist()[:10])
print("kb bad group:", k[~k["group"].isin(
    ["subject", "size", "placement", "style", "mood", "theme", "audience", "junk"])]["term"].tolist()[:10])

terms = set(k["term"])
print("\n-- 4. parents missing as terms --")
missing_par = sorted({p for p in k["parent"] if p and p not in terms})
print(len(missing_par), missing_par[:20])
print("-- 5. junk-status rows that look like design terms --")
junk = k[k["status"] == "ignore"]
print(junk[["term", "group"]].to_string())
print("-- 6. approved/new rows that look like promo/shop junk --")
promo_re = re.compile(r"bogo|b1g1|sale|new arrival|trending|top sell|best sell|products (above|below)|buy \d|get \d|free\b|offer|pack|bundle|preorder|recent|this week|christmas|halloween|\bipl\b|influencer|all designs|^all$", re.I)
sus = k[k["status"] != "ignore"]
sus = sus[sus["term"].apply(lambda t: bool(promo_re.search(t)))]
print(sus[["term", "group", "status", "count"]].to_string() or "(none)")

print("\n-- 7. synonym/variant equals another term (should have been removed) --")
bad = []
for _, r in k.iterrows():
    for col in ("synonyms", "variants"):
        for a in str(r[col]).split("|"):
            a = a.strip().lower()
            if a and a in terms and a != r["term"].lower():
                bad.append((r["term"], col, a))
print(len(bad), bad[:15])
print("-- 8. synonym listed as variant of same row or vice versa --")
overlap = 0
for _, r in k.iterrows():
    s = {x.strip().lower() for x in str(r["synonyms"]).split("|") if x.strip()}
    v = {x.strip().lower() for x in str(r["variants"]).split("|") if x.strip()}
    if s & v:
        overlap += 1
        if overlap <= 5:
            print("  ", r["term"], s & v)
print("rows with syn/var overlap:", overlap)
print("-- 9. placeholder/unsure notes --")
print(k[k["note"].str.contains("unsure", na=False)][["term", "group", "count", "status"]].to_string())
print("-- 10. single-char / numeric-only terms --")
print(k[k["term"].apply(lambda t: len(t) <= 2 or bool(re.fullmatch(r"[\d\s\-/xX]+", t)))][["term", "group", "status"]].to_string() or "(none)")

print("\n-- 11. wiki labels missing from KB (term/syn/var) --")
pool = set(terms)
for _, r in k.iterrows():
    for col in ("synonyms", "variants"):
        for a in str(r[col]).split("|"):
            if a.strip():
                pool.add(a.strip().lower())
wl = {x.lower() for x in w["label"]}
missing = sorted(wl - pool)
print(len(missing), missing[:25])
print("-- 12. KB terms missing from wiki labels (expect merges) --")
wl_raw = {str(x).strip().lower() for x in w["label"]}
extra = sorted(terms - wl_raw)
print(len(extra), extra[:25])
print("-- 13. suspicious: approved/new with count < 3 --")
print(k[(k["status"] != "ignore") & (pd.to_numeric(k["count"], errors="coerce").fillna(99) < 3)][["term", "group", "count", "status"]].to_string() or "(none)")
print("-- 14. non-ascii / encoding damage check --")
weird = k[k["term"].apply(lambda t: "�" in t or bool(re.search(r"[\x00-\x08]", t)))]
print("kb rows with replacement chars:", len(weird))
weird_w = w[w["label"].apply(lambda t: "�" in t)]
print("wiki rows with replacement chars:", len(weird_w), weird_w["label"].tolist()[:10])
