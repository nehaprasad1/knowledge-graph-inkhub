"""TF-IDF + cosine similarity engine for tattoo recommendations.

Reads data/products_clean.csv + kb/knowledge_base.csv, builds/plain TF-IDF
vectors with content(88%)/fit(12%) split, writes out/similar.csv,
out/categories.csv, out/bundles.csv, out/search_index.json + report.
"""
import os
import re
import json
import math
from collections import defaultdict
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(BASE, "data", "products_clean.csv")
KB_PATH = os.path.join(BASE, "kb", "knowledge_base.csv")
OUTDIR = os.path.join(BASE, "out")

GROUP_WEIGHTS = {
    "theme": 1.0, "subject": 1.0,
    "mood": 0.8, "style": 0.7,
    "audience": 0.25, "size": 0.2, "placement": 0.08,
}
CONTENT_GROUPS = {"theme", "subject", "style", "mood"}
FIT_GROUPS = {"audience", "size", "placement"}
CONTENT_SCALE = 0.88
FIT_SCALE = 0.12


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


def load_kb():
    kb = pd.read_csv(KB_PATH, dtype=str, keep_default_na=False).fillna("")
    for c in ["term", "group", "parent", "synonyms", "hindi", "variants", "status", "note"]:
        if c not in kb.columns:
            kb[c] = ""
        kb[c] = kb[c].astype(str).str.strip()
        kb[c] = kb[c].apply(lambda s: "" if s.lower() == "nan" else s)
    # alias -> term (skip ignored rows); first (highest count) wins
    kb["_count"] = pd.to_numeric(kb.get("count", "0"), errors="coerce").fillna(0)
    kb = kb.sort_values(by=["_count", "term"], ascending=[False, True]).reset_index(drop=True)
    alias2term = {}
    term_info = {}  # term -> {group, parent}
    for _, r in kb.iterrows():
        term = r["term"].strip().lower()
        if not term:
            continue
        status = r["status"].strip().lower()
        if status == "ignore":
            continue
        group = (r["group"] or "subject").strip().lower()
        parent = r["parent"].strip().lower()
        if term not in term_info:
            term_info[term] = {"group": group, "parent": parent}
        for col in ("synonyms", "variants", "hindi"):
            for a in str(r[col]).split("|"):
                a = a.strip().lower()
                if a and a not in alias2term:
                    alias2term[a] = term
        if term not in alias2term:
            alias2term[term] = term
    return kb, alias2term, term_info


def louvain_clusters(n, edges):
    """Simple Louvain on undirected weighted graph. edges: dict (i,j)->w with i<j."""
    adj = [dict() for _ in range(n)]
    for (i, j), w in edges.items():
        adj[i][j] = adj[i].get(j, 0.0) + w
        adj[j][i] = adj[j].get(i, 0.0) + w
    comm = list(range(n))
    deg = [sum(d.values()) for d in adj]
    m2 = sum(deg)  # 2m
    if m2 == 0:
        return [0] * n

    def modularity_gain(node, target_comm, comm_deg):
        # gain of moving isolated node into target community (simplified)
        k_i = deg[node]
        k_in = sum(w for nb, w in adj[node].items() if comm[nb] == target_comm)
        return k_in - comm_deg.get(target_comm, 0.0) * k_i / m2

    improved = True
    passes = 0
    while improved and passes < 10:
        improved = False
        passes += 1
        comm_deg = defaultdict(float)
        for i in range(n):
            comm_deg[comm[i]] += deg[i]
        for i in range(n):
            cur = comm[i]
            # temporarily remove
            comm_deg[cur] -= deg[i]
            best_c, best_gain = cur, 0.0
            seen = set()
            for nb in adj[i]:
                c = comm[nb]
                if c in seen:
                    continue
                seen.add(c)
                g = modularity_gain(i, c, comm_deg)
                if g > best_gain:
                    best_gain = g
                    best_c = c
            comm[i] = best_c
            comm_deg[best_c] += deg[i]
            if best_c != cur:
                improved = True
    # relabel to 0..k
    mapping = {}
    out = []
    for c in comm:
        if c not in mapping:
            mapping[c] = len(mapping)
        out.append(mapping[c])
    return out


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    if not os.path.exists(CLEAN):
        print(f"ERROR: {CLEAN} not found. Run clean.py first.")
        return
    if not os.path.exists(KB_PATH):
        print(f"ERROR: {KB_PATH} not found.")
        return
    df = pd.read_csv(CLEAN, dtype=str, keep_default_na=False).fillna("")
    kb, alias2term, term_info = load_kb()
    N = len(df)
    print(f"designs: {N}, live: {int((df['live'].astype(str) == 'True').sum())}, kb terms (non-ignored): {len(term_info)}")

    # --- map labels -> terms per product ---
    prod_terms = []  # list of dict term -> source weight (max)
    for _, row in df.iterrows():
        labels = [l.strip().lower() for l in str(row.get("labels", "")).split("|") if l.strip()]
        sources = [s.strip() for s in str(row.get("label_sources", "")).split("|")]
        if len(sources) != len(labels):
            sources = ["1.0"] * len(labels)
        t2s = {}
        for lab, s in zip(labels, sources):
            try:
                sw = float(s)
            except Exception:
                sw = 1.0
            term = alias2term.get(lab)
            if term is None or term not in term_info:
                continue
            if term not in t2s or sw > t2s[term]:
                t2s[term] = sw
        # add parent themes at 0.4
        for t in list(t2s.keys()):
            p = term_info[t].get("parent", "")
            if p and p in term_info:
                if p not in t2s or 0.4 > t2s[p]:
                    # only add if not already stronger
                    if p not in t2s:
                        t2s[p] = 0.4
        prod_terms.append(t2s)

    # --- document frequency + idf ---
    df_counts = defaultdict(int)
    for t2s in prod_terms:
        for t in t2s:
            df_counts[t] += 1
    idf = {}
    for t, c in df_counts.items():
        idf[t] = math.log((1 + N) / (1 + c)) + 1
    # themes never seen get idf for N (df=0)? include parents
    for t in term_info:
        if t not in idf:
            idf[t] = math.log((1 + N) / 1) + 1

    # --- build weighted vectors ---
    vecs = []  # dict term -> raw weight (idf*group*source)
    for t2s in prod_terms:
        v = {}
        for t, sw in t2s.items():
            g = term_info[t]["group"] if t in term_info else "subject"
            gw = GROUP_WEIGHTS.get(g, 1.0)
            v[t] = idf.get(t, 1.0) * gw * sw
        vecs.append(v)

    # split content/fit, normalise blocks, scale
    final_vecs = []
    for v in vecs:
        c = {t: w for t, w in v.items() if (term_info.get(t, {}).get("group", "subject") in CONTENT_GROUPS)}
        f = {t: w for t, w in v.items() if (term_info.get(t, {}).get("group", "subject") in FIT_GROUPS)}
        cn = math.sqrt(sum(x * x for x in c.values())) or 0.0
        fn = math.sqrt(sum(x * x for x in f.values())) or 0.0
        fv = {}
        if cn > 0:
            for t, w in c.items():
                fv[t] = (w / cn) * CONTENT_SCALE
        if fn > 0:
            for t, w in f.items():
                fv[t] = (w / fn) * FIT_SCALE
        final_vecs.append(fv)

    # content term sets for 'because'
    content_sets = [
        {t for t in v if term_info.get(t, {}).get("group", "subject") in CONTENT_GROUPS}
        for v in vecs
    ]

    # --- similarity matrix (dot product) ---
    # build term index for numpy
    all_terms = sorted({t for fv in final_vecs for t in fv})
    tix = {t: i for i, t in enumerate(all_terms)}
    M = np.zeros((N, len(all_terms)))
    for i, fv in enumerate(final_vecs):
        for t, w in fv.items():
            M[i, tix[t]] = w
    S = M @ M.T
    np.fill_diagonal(S, -1)  # exclude self from recs (restore later for clustering)

    live_mask = (df["live"].astype(str) == "True").values
    live_idx = [i for i in range(N) if live_mask[i]]

    # --- similar.csv ---
    sim_rows = []
    for i in range(N):
        src_id = df.iloc[i]["id"]
        src_title = df.iloc[i]["title"]
        # candidates: live only, exclude self
        cands = []
        for j in live_idx:
            if j == i:
                continue
            s = float(S[i, j])
            if s >= 0.15:
                cands.append((s, j))
        cands.sort(reverse=True)
        for rank, (s, j) in enumerate(cands[:10], start=1):
            shared = content_sets[i] & content_sets[j]
            shared_sorted = sorted(shared, key=lambda t: idf.get(t, 0), reverse=True)[:5]
            sim_rows.append({
                "id": src_id, "title": src_title,
                "rec_id": df.iloc[j]["id"], "rec_title": df.iloc[j]["title"],
                "rank": rank, "score": round(s, 4),
                "because": "|".join(shared_sorted),
            })
    sim_df = pd.DataFrame(sim_rows, columns=["id", "title", "rec_id", "rec_title", "rank", "score", "because"])
    sim_df.to_csv(os.path.join(OUTDIR, "similar.csv"), index=False, encoding="utf-8")

    # --- categories.csv (themes, styles, cluster, needs_tags) ---
    # theme list: terms with group theme + all parents
    themes = sorted({info["parent"] for info in term_info.values() if info.get("parent")} | {t for t, info in term_info.items() if info.get("group") == "theme"})
    themes = [t for t in themes if t]
    # per-product theme scores: sum of content weights of member terms
    cat_rows = []
    for i in range(N):
        v = vecs[i]
        # total content weight for normalisation
        tot = sum(w for t, w in v.items() if term_info.get(t, {}).get("group") in CONTENT_GROUPS) or 1.0
        tscores = {}
        for th in themes:
            s = 0.0
            for t, w in v.items():
                if term_info.get(t, {}).get("group") not in CONTENT_GROUPS:
                    continue
                if t == th or term_info.get(t, {}).get("parent") == th:
                    s += w
            tscores[th] = s / tot
        # main + all >=0.25
        main_theme = max(tscores, key=lambda k: tscores[k]) if tscores else ""
        if tscores.get(main_theme, 0) == 0:
            main_theme = ""
        all_th = sorted([t for t, s in tscores.items() if s >= 0.25], key=lambda t: tscores[t], reverse=True)
        # every product keeps at least its best theme, otherwise tattoos
        # with diverse tags end up with no all_themes (no collections upstream)
        if main_theme and main_theme not in all_th:
            all_th = sorted(all_th + [main_theme], key=lambda t: tscores[t], reverse=True)
        styles = sorted({t for t in vecs[i] if term_info.get(t, {}).get("group") == "style"})
        n_labels = len([l for l in str(df.iloc[i].get("labels", "")).split("|") if l.strip()])
        n_content = len(content_sets[i])
        needs = (n_labels < 5) or (n_content < 2) or (str(df.iloc[i].get("labels", "")).strip() == "")
        cat_rows.append({
            "id": df.iloc[i]["id"], "title": df.iloc[i]["title"],
            "main_theme": main_theme,
            "all_themes": "|".join(all_th),
            "theme_scores": ";".join([f"{t}:{tscores[t]:.2f}" for t in all_th]),
            "styles": "|".join(styles),
            "n_labels": n_labels, "n_content_terms": n_content,
            "needs_tags": bool(needs),
        })
    # Louvain on 3-NN graph (all nodes, full similarity incl. self restored)
    np.fill_diagonal(S, 1.0)
    edges = {}
    for i in range(N):
        row = S[i].copy()
        row[i] = -1
        top3 = np.argsort(row)[-3:]
        for j in top3:
            if row[j] <= 0:
                continue
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            w = float(row[j])
            if (a, b) not in edges or w > edges[(a, b)]:
                edges[(a, b)] = w
    clusters = louvain_clusters(N, edges)
    for r, c in zip(cat_rows, clusters):
        r["cluster"] = int(c)
    cat_df = pd.DataFrame(cat_rows, columns=["id", "title", "main_theme", "all_themes", "theme_scores", "styles", "n_labels", "n_content_terms", "needs_tags", "cluster"])
    cat_df.to_csv(os.path.join(OUTDIR, "categories.csv"), index=False, encoding="utf-8")

    # --- bundles.csv: one 5-pack per theme ---
    # candidates per theme
    df_reset = df.reset_index(drop=True)
    cat_by_id = {r["id"]: r for r in cat_rows}
    bundles = []
    for th in sorted(themes):
        cands = []
        for i in range(N):
            row = df_reset.iloc[i]
            title = str(row["title"])
            if "pack" in title.lower():
                continue
            if str(row["live"]) != "True":
                continue
            try:
                stock = int(float(str(row.get("stock", "0"))))
            except Exception:
                stock = 0
            if stock <= 0:
                continue
            cat = cat_by_id.get(row["id"], {})
            all_th = str(cat.get("all_themes", "")).split("|") if cat.get("all_themes") else []
            main = cat.get("main_theme", "")
            if th != main and th not in all_th:
                continue
            # strong own-tag evidence: >=1 tag-source (1.0) term in this theme
            labels = [l.strip().lower() for l in str(row.get("labels", "")).split("|") if l.strip()]
            sources = str(row.get("label_sources", "")).split("|")
            ok = False
            for lab, s in zip(labels, sources):
                term = alias2term.get(lab)
                if term and s.strip() == "1.0":
                    if term == th or term_info.get(term, {}).get("parent") == th:
                        ok = True
                        break
            if not ok:
                continue
            # theme fit score
            ts = 0.0
            for part in str(cat.get("theme_scores", "")).split(";"):
                if part.startswith(th + ":"):
                    try:
                        ts = float(part.split(":")[1])
                    except Exception:
                        pass
            cands.append((ts, i))
        if len(cands) < 5:
            continue
        cands.sort(reverse=True)
        # greedy pick
        chosen = [cands[0][1]]
        # sizes helper
        def sizes_of(i):
            return set(s for s in str(df_reset.iloc[i].get("sizes_inch", "")).split("|") if s.strip())
        used_sizes = set(sizes_of(chosen[0]))
        # fit-block cosine helper
        fit_vecs = []
        for i in range(N):
            f = {t: w for t, w in final_vecs[i].items() if term_info.get(t, {}).get("group") in FIT_GROUPS}
            n = math.sqrt(sum(x * x for x in f.values())) or 1.0
            fit_vecs.append({t: w / n for t, w in f.items()})
        cands_rest = [i for _, i in cands[1:]]
        while len(chosen) < 5 and cands_rest:
            best, best_score = None, -1e9
            for i in cands_rest:
                if i in chosen:
                    continue
                ts = next((s for s, j in cands if j == i), 0)
                # mean fit cosine with chosen
                fits = []
                for c in chosen:
                    a, b = fit_vecs[i], fit_vecs[c]
                    common = set(a) & set(b)
                    fits.append(sum(a[t] * b[t] for t in common))
                avg_fit = sum(fits) / len(fits) if fits else 0
                sims = [float(S[i, c]) for c in chosen]
                penalty = 0.5 if (sims and max(sims) > 0.75) else 0.0
                bonus = 0.1 if (sizes_of(i) - used_sizes) else 0.0
                score = ts + avg_fit - penalty + bonus
                if score > best_score:
                    best_score, best = score, i
            if best is None:
                break
            chosen.append(best)
            used_sizes |= sizes_of(best)
            cands_rest = [x for x in cands_rest if x != best]
        if len(chosen) < 5:
            continue
        titles = [str(df_reset.iloc[i]["title"]) for i in chosen]
        ids = [str(df_reset.iloc[i]["id"]) for i in chosen]
        prices = []
        for i in chosen:
            try:
                prices.append(float(str(df_reset.iloc[i].get("minPrice", "0")) or 0))
            except Exception:
                prices.append(0.0)
        total = round(sum(prices), 2)
        sugg = round(total * 0.8, 2)
        all_sizes = sorted({s for i in chosen for s in sizes_of(i)})
        bundles.append({
            "bundle_id": f"bundle-{th.replace(' ', '-')}",
            "theme": th,
            "tattoo_ids": "|".join(ids),
            "titles": " || ".join(titles),
            "count": 5,
            "total_price": total,
            "suggested_price": sugg,
            "sizes": "|".join(all_sizes),
        })
    bun_df = pd.DataFrame(bundles, columns=["bundle_id", "theme", "tattoo_ids", "titles", "count", "total_price", "suggested_price", "sizes"])
    bun_df.to_csv(os.path.join(OUTDIR, "bundles.csv"), index=False, encoding="utf-8")

    # --- search_index.json ---
    products = []
    for i in range(N):
        row = df_reset.iloc[i]
        products.append({
            "id": str(row.get("id", "")),
            "title": str(row.get("title", "")),
            "handle": str(row.get("handle", "")),
            "live": str(row.get("live", "")) == "True",
            "stock": str(row.get("stock", "")),
            "minPrice": str(row.get("minPrice", "")),
            "maxPrice": str(row.get("maxPrice", "")),
            "sizes_inch": str(row.get("sizes_inch", "")),
            "labels": str(row.get("labels", "")),
            "vector": {t: round(w, 6) for t, w in final_vecs[i].items()},
            "content_terms": sorted(content_sets[i]),
        })
    index = {
        "terms": {t: {"idf": round(idf.get(t, 1.0), 6), "group": term_info[t]["group"], "parent": term_info[t]["parent"]} for t in sorted(term_info)},
        "idf": {t: round(v, 6) for t, v in idf.items()},
        "group_weights": GROUP_WEIGHTS,
        "content_scale": CONTENT_SCALE, "fit_scale": FIT_SCALE,
        "products": products,
        "kb": kb[["term", "group", "parent", "synonyms", "hindi", "variants", "count", "status", "note"]].to_dict(orient="records"),
    }
    with open(os.path.join(OUTDIR, "search_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)

    print("=== ENGINE REPORT ===")
    print(f"designs: {N}, live designs: {len(live_idx)}")
    print(f"mapped terms (df>0): {len(df_counts)}, all terms: {len(term_info)}, themes: {len(themes)}")
    print(f"themes: {', '.join(sorted(themes))}")
    print(f"rows written: similar.csv={len(sim_df)}, categories.csv={len(cat_df)}, bundles.csv={len(bun_df)}")
    print(f"bundles: {len(bun_df)}")
    if len(bun_df):
        print(bun_df[["bundle_id", "theme", "total_price", "suggested_price"]].to_string(index=False))


if __name__ == "__main__":
    main()
