"""Convert wiki.csv into kb/knowledge_base.csv (pandas only)."""
import os, re
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
WIKI = os.path.join(BASE, "wiki.csv")
OUTDIR = os.path.join(BASE, "kb")
OUT = os.path.join(OUTDIR, "knowledge_base.csv")
TERMS = os.path.join(BASE, "terms_for_ai.txt")

def clean(s):
    if pd.isna(s):
        return ""
    s = str(s).strip()
    if s.lower() == "nan":
        return ""
    return s

def norm_key(t):
    n = re.sub(r"[^a-z0-9]", "", t.lower())
    if len(n) > 3 and n.endswith("s"):
        return n[:-1]
    return n

def main():
    if not os.path.exists(WIKI):
        print(f"ERROR: file not found: {WIKI}")
        return
    w = pd.read_csv(WIKI, dtype=str, keep_default_na=False).fillna("")
    for c in ["label", "meaning", "type", "theme", "same_as", "hindi", "related", "count", "examples", "notes"]:
        if c not in w.columns:
            print(f"ERROR: wiki.csv missing column: {c}")
            return
    w["term"] = w["label"].astype(str).str.strip().str.lower()
    w["group"] = w["type"].astype(str).str.strip().str.lower()
    w["parent"] = w["theme"].astype(str).str.strip().str.lower()
    w["count_n"] = pd.to_numeric(w["count"], errors="coerce").fillna(0).astype(int)
    # base rows
    rows = []
    for _, r in w.iterrows():
        rows.append({
            "term": clean(r["term"]),
            "group": clean(r["group"]) or "subject",
            "parent": clean(r["parent"]),
            "synonyms": "|".join([x.strip().lower() for x in clean(r["same_as"]).split("|") if x.strip()]),
            "hindi": "|".join([x.strip() for x in clean(r["hindi"]).split("|") if x.strip()]),
            "variants": "",
            "count": int(r["count_n"]),
            "status": "",
            "note": clean(r["notes"]),
            "_related": clean(r["related"]),
        })
    df = pd.DataFrame(rows)
    df = df[df["term"] != ""].copy()
    n_start = len(df)
    # merge spellings: group by norm key
    df["_key"] = df["term"].apply(norm_key)
    merged_count = 0
    out = []
    for key, g in df.groupby("_key"):
        if len(g) == 1:
            out.append(g.iloc[0].to_dict())
            continue
        g = g.sort_values(by=["count", "term"], ascending=[False, True])
        keep = g.iloc[0].to_dict()
        others = g.iloc[1:]
        var = []
        syn = [s for s in keep["synonyms"].split("|") if s]
        hin = [h for h in keep["hindi"].split("|") if h]
        cnt = int(keep["count"])
        notes = [keep["note"]] if keep["note"] else []
        for _, o in others.iterrows():
            var.append(o["term"])
            cnt += int(o["count"])
            for s in o["synonyms"].split("|"):
                if s.strip() and s.strip() not in syn:
                    syn.append(s.strip())
            for h in o["hindi"].split("|"):
                if h.strip() and h.strip() not in hin:
                    hin.append(h.strip())
            if o["note"] and o["note"] not in notes:
                notes.append(o["note"])
            merged_count += 1
        keep["variants"] = "|".join(var)
        keep["synonyms"] = "|".join(syn)
        keep["hindi"] = "|".join(hin)
        keep["count"] = cnt
        if keep["note"]:
            keep["note"] = keep["note"] + "; merged: " + "|".join(var)
        else:
            keep["note"] = "merged: " + "|".join(var)
        out.append(keep)
    df = pd.DataFrame(out).drop(columns=["_key"], errors="ignore")
    # synonym/variant must not equal another term; merge conflicts
    terms = set(df["term"].tolist())
    # if synonym equals another term, drop it from synonyms (keep term), note it
    for i in df.index:
        term_i = df.at[i, "term"]
        syns = [s.strip().lower() for s in str(df.at[i, "synonyms"]).split("|") if s.strip()]
        fixed = [s for s in syns if s not in terms and s != term_i]
        if len(fixed) != len(syns):
            df.at[i, "synonyms"] = "|".join(fixed)
            df.at[i, "note"] = (df.at[i, "note"] + "; " if df.at[i, "note"] else "") + "synonym-equals-term removed"
        vars_ = [v.strip().lower() for v in str(df.at[i, "variants"]).split("|") if v.strip()]
        df.at[i, "variants"] = "|".join([v for v in vars_ if v != term_i])
    # synonym used by only one term: keep first (highest count), remove elsewhere
    df = df.sort_values(by=["count", "term"], ascending=[False, True]).reset_index(drop=True)
    seen_syn = {}
    for i in df.index:
        syns = [s for s in str(df.at[i, "synonyms"]).split("|") if s]
        keep_syn = []
        for s in syns:
            if s not in seen_syn:
                seen_syn[s] = df.at[i, "term"]
                keep_syn.append(s)
        df.at[i, "synonyms"] = "|".join(keep_syn)
    # drop synonyms already listed as variants of the same term
    for i in df.index:
        vv = {v for v in str(df.at[i, "variants"]).split("|") if v.strip()}
        ss = [s for s in str(df.at[i, "synonyms"]).split("|") if s.strip() and s.strip() not in vv]
        df.at[i, "synonyms"] = "|".join(ss)
    # status
    def status_of(r):
        if r["group"] == "junk":
            return "ignore"
        if r["group"] in ("placement", "size", "audience"):
            return "approved"
        return "new"
    df["status"] = df.apply(status_of, axis=1)
    # parents must exist as theme rows
    parents = sorted({p for p in df["parent"].tolist() if p})
    existing = set(df["term"].tolist())
    added = 0
    new_rows = []
    for p in parents:
        if p not in existing:
            new_rows.append({"term": p, "group": "theme", "parent": "", "synonyms": "", "hindi": "", "variants": "", "count": 0, "status": "new", "note": "auto-added theme parent"})
            added += 1
    if new_rows:
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    # final cleanup: no nan text
    for c in ["term", "group", "parent", "synonyms", "hindi", "variants", "status", "note"]:
        df[c] = df[c].fillna("").astype(str).str.strip()
        df[c] = df[c].apply(lambda s: "" if s.lower() == "nan" else s)
    df = df.sort_values(by=["count", "term"], ascending=[False, True]).reset_index(drop=True)
    os.makedirs(OUTDIR, exist_ok=True)
    df[["term", "group", "parent", "synonyms", "hindi", "variants", "count", "status", "note"]].to_csv(OUT, index=False, encoding="utf-8")
    # checks
    labels = []
    if os.path.exists(TERMS):
        for line in open(TERMS, encoding="utf-8"):
            line = line.strip()
            if line:
                labels.append(line.split(" | ")[0].strip().lower())
    wiki_n = len(pd.read_csv(WIKI, dtype=str, keep_default_na=False))
    kb_terms = set(df["term"].tolist())
    var_pool, syn_pool = set(), set()
    for _, r in df.iterrows():
        for v in str(r["variants"]).split("|"):
            if v.strip():
                var_pool.add(v.strip().lower())
        for s in str(r["synonyms"]).split("|"):
            if s.strip():
                syn_pool.add(s.strip().lower())
    covered = kb_terms | var_pool | syn_pool
    missing = [l for l in labels if l not in covered]
    print(f"labels in terms_for_ai.txt: {len(labels)}")
    print(f"rows in wiki.csv: {wiki_n}")
    print(f"knowledge-base terms: {len(df)} (started {n_start}, merged {merged_count}, theme parents added {added})")
    print(f"ignored rows: {int((df['status'] == 'ignore').sum())}")
    print(f"rows with notes: {int((df['note'] != '').sum())}")
    print("terms per theme parent:")
    print(df[df["parent"] != ""]["parent"].value_counts().head(15).to_string() if (df["parent"] != "").any() else "(none)")
    print(f"terms per group:\n{df['group'].value_counts().to_string()}")
    print(f"missing labels: {len(missing)}")
    for m in missing[:20]:
        print("  MISSING:", m)

if __name__ == "__main__":
    main()
