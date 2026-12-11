"""Search tattoos via knowledge-base term mapping + cosine similarity.

Usage:
    python search.py "query words" [--max-price X] [--size xs|s|m|l|xl] [--limit N]

- split query into words, match whole phrases first, then fuzzy-match single
  words (ratio >= 0.8; words of 3 letters or fewer must match exactly) against
  every term, variant, synonym and hindi word
- map to terms, add parent themes at 0.3
- rank tattoos by cosine similarity with +0.15 if a query word is in the title
- filters --max-price, --size; live only
"""
import os
import re
import json
import math
import argparse
import difflib
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(BASE, "out", "search_index.json")

GROUP_WEIGHTS = {
    "theme": 1.0, "subject": 1.0, "mood": 0.8, "style": 0.7,
    "audience": 0.25, "size": 0.2, "placement": 0.08,
}
CONTENT_GROUPS = {"theme", "subject", "style", "mood"}


def size_in_bucket(sizes_str, bucket):
    bucket = bucket.lower()
    sizes = []
    for p in str(sizes_str or "").split("|"):
        p = p.strip()
        if not p:
            continue
        try:
            sizes.append(float(p))
        except Exception:
            pass
    if not sizes:
        return False
    def match(s):
        if bucket == "xs":
            return s < 2.0
        if bucket == "s":
            return 2.0 <= s <= 3.0
        if bucket == "m":
            return 3.0 < s <= 4.5
        if bucket == "l":
            return 4.5 < s <= 7.0
        if bucket == "xl":
            return s > 7.0
        return False
    return any(match(s) for s in sizes)


def build_alias_index(kb_rows):
    alias2term = {}
    for r in kb_rows:
        if str(r.get("status", "")).lower() == "ignore":
            continue
        term = str(r.get("term", "")).strip().lower()
        if not term:
            continue
        if term not in alias2term:
            alias2term[term] = term
        for col in ("synonyms", "variants", "hindi"):
            for a in str(r.get(col, "") or "").split("|"):
                a = a.strip().lower()
                if a and a not in alias2term:
                    alias2term[a] = term
    return alias2term


def map_query(query, alias2term, terms):
    q = query.strip().lower()
    q = re.sub(r"\s+", " ", q)
    mapped = {}  # term -> evidence string
    # 1) whole-phrase matches first (multi-word aliases + full query)
    words = q.split()
    # try longest phrases first
    for n in range(len(words), 1, -1):
        for i in range(len(words) - n + 1):
            phrase = " ".join(words[i:i + n])
            if phrase in alias2term:
                t = alias2term[phrase]
                mapped.setdefault(t, f"phrase:{phrase}")
    # 2) single words: exact then fuzzy
    aliases = list(alias2term.keys())
    for w in words:
        if not w:
            continue
        if w in alias2term:
            mapped.setdefault(alias2term[w], f"word:{w}")
            continue
        if len(w) <= 3:
            continue  # must match exactly
        best, best_r = None, 0.0
        for a in aliases:
            if " " in a:
                continue  # single-word fuzzy only against single-word aliases
            if abs(len(a) - len(w)) > 3:
                continue
            r = difflib.SequenceMatcher(None, w, a).ratio()
            if r > best_r:
                best_r, best = r, a
        if best and best_r >= 0.8:
            mapped.setdefault(alias2term[best], f"fuzzy:{w}~{best}({best_r:.2f})")
    # 3) add parents at 0.3 (mark them)
    parents = {}
    for t in list(mapped.keys()):
        p = terms.get(t, {}).get("parent", "")
        if p and p in terms and p not in mapped:
            parents[p] = f"parent-of:{t}"
    mapped.update(parents)
    return mapped


def query_vector(mapped_terms, terms, idf, is_parent):
    v = {}
    for t in mapped_terms:
        info = terms.get(t, {"group": "subject"})
        g = info.get("group", "subject")
        gw = GROUP_WEIGHTS.get(g, 1.0)
        src = 0.3 if is_parent.get(t, False) else 1.0
        v[t] = idf.get(t, 1.0) * gw * src
    # split/normalise/scale like engine
    c = {t: w for t, w in v.items() if terms.get(t, {}).get("group", "subject") in CONTENT_GROUPS}
    f = {t: w for t, w in v.items() if terms.get(t, {}).get("group", "subject") not in CONTENT_GROUPS}
    cn = math.sqrt(sum(x * x for x in c.values())) or 0.0
    fn = math.sqrt(sum(x * x for x in f.values())) or 0.0
    qv = {}
    if cn > 0:
        for t, w in c.items():
            qv[t] = (w / cn) * 0.88
    if fn > 0:
        for t, w in f.items():
            qv[t] = (w / fn) * 0.12
    return qv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?", default="")
    ap.add_argument("--max-price", type=float, default=None)
    ap.add_argument("--size", type=str, default=None)
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()
    if not args.query:
        print("Usage: python search.py \"query\" [--max-price X] [--size xs|s|m|l|xl]")
        return
    if not os.path.exists(INDEX_PATH):
        print(f"ERROR: {INDEX_PATH} not found. Run build_engine.py first.")
        return
    with open(INDEX_PATH, encoding="utf-8") as f:
        index = json.load(f)
    terms = index["terms"]
    idf = {k: float(v) for k, v in index.get("idf", {}).items()}
    kb_rows = index.get("kb", [])
    alias2term = build_alias_index(kb_rows)

    mapped = map_query(args.query, alias2term, terms)
    if not mapped:
        print(f'No terms matched for query: "{args.query}"')
        print("Hint: check kb/knowledge_base.csv for a missing synonym or wrong parent.")
        return
    is_parent = {t: v.startswith("parent-of:") for t, v in mapped.items()}
    qv = query_vector(mapped, terms, idf, is_parent)

    qwords = [w for w in re.sub(r"\s+", " ", args.query.strip().lower()).split() if w]
    results = []
    for p in index["products"]:
        if not p.get("live"):
            continue
        if args.max_price is not None:
            try:
                mp = float(p.get("minPrice") or 0)
            except Exception:
                mp = 0
            if mp > args.max_price:
                continue
        if args.size and not size_in_bucket(p.get("sizes_inch", ""), args.size):
            continue
        pv = p.get("vector", {})
        score = sum(qv.get(t, 0.0) * pv.get(t, 0.0) for t in qv)
        title_l = str(p.get("title", "")).lower()
        bonus = 0.15 if any(w in title_l for w in qwords if len(w) > 2) else 0.0
        # single-char/short words: exact word match
        if bonus == 0 and any(re.search(r"\b" + re.escape(w) + r"\b", title_l) for w in qwords):
            bonus = 0.15
        results.append((score + bonus, score, bonus, p))
    results.sort(key=lambda x: x[0], reverse=True)
    print(f'Query: "{args.query}" -> terms: ' + ", ".join([f"{t} [{mapped[t]}]" for t in mapped]))
    shown = 0
    for total, base, bonus, p in results[:args.limit]:
        if total <= 0:
            continue
        print(f"{total:.4f} (base {base:.4f} + title {bonus:.2f}) | {p['title']} | id={p['id']} | Rs.{p['minPrice']} | sizes={p.get('sizes_inch','')} | live={p.get('live')}")
        shown += 1
    if shown == 0:
        print("No results (all scores <= 0 or filtered out).")
        print("Hint: check kb/knowledge_base.csv for a missing synonym or wrong parent.")


if __name__ == "__main__":
    main()
