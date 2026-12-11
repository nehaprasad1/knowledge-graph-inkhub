"""Mine product descriptions for new wiki/KB candidate terms.

Reads data/allProductDescription.csv (description), counts words and 2-word
phrases, drops boilerplate/stopwords and anything already in the KB, and
writes kb/description_candidates.csv for human review.
Uses only pandas + sklearn + stdlib.
"""
import os
import re

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

BASE = os.path.dirname(os.path.abspath(__file__))
DESC_CSV = os.path.join(BASE, "data", "allProductDescription.csv")
KB_CSV = os.path.join(BASE, "kb", "knowledge_base.csv")
OUT_CSV = os.path.join(BASE, "kb", "description_candidates.csv")

WORD_RE = re.compile(r"[a-z0-9\u0900-\u097f]+")

# marketing-template boilerplate found across descriptions (not design concepts)
BOILERPLATE = {
    "tattoo", "tattoos", "tattooed", "semi", "permanent", "hyper", "realistic",
    "long", "lasting", "lasts", "waterproof", "sweatproof", "fades", "fade",
    "naturally", "natural", "skin", "friendly", "organic", "safe", "gentle",
    "toxic", "ingredients", "formula", "pain", "painless", "needles", "needle",
    "alternative", "commitment", "style", "stylish", "stylishly", "wear",
    "everyday", "lifestyle", "application", "apply", "peel", "press", "quick",
    "easy", "design", "designs", "designed", "collection", "brand", "leading",
    "trusted", "india", "inkhub", "explore", "shop", "shopping", "price",
    "shipping", "delivery", "order", "buy", "pack", "packs", "just", "get",
    "look", "looks", "like", "real", "truly", "perfect", "perfectly", "premium",
    "quality", "without", "with", "from", "into", "onto", "last", "week",
    "weeks", "days", "hours", "minutes", "longer", "stay", "stays", "visible",
    "stay", "proper", "care", "ensure", "using", "use", "used", "make", "makes",
    "made", "whether", "both", "each", "every", "ideal", "great", "good",
    "best", "better", "strong", "rich", "vibrant", "bold", "clean", "sleek",
    "minimal", "simple", "intricate", "intricately", "detailed", "detailedly",
    "beautiful", "beautifully", "graceful", "stunning", "unique", "special",
    "personal", "personality", "lifestyle", "aesthetic", "aesthetics",
    "symbol", "symbolic", "symbolizes", "symbolises", "represents", "represent",
    "reflects", "embodies", "captures", "express", "expression", "meaning",
    "meaningful", "inspired", "inspiration", "art", "artwork", "ink", "body",
    "skin", "wearable", "temporary", "daily", "routine", "occasion",
    "occasions", "festival", "festive", "party", "parties", "event", "events",
    "photoshoot", "shoot", "selfies", "statement", "turn", "heads", "stand",
    "standout", "effortless", "effortlessly", "seamless", "blend", "blends",
    "residue", "hassle", "remove", "removal", "zero", "100", "water", "sweat",
    "resistant", "proof", "smudge", "smudgeproof", "transfer", "skin", "tone",
    "tones", "types", "dermatologically", "tested", "vegan", "cruelty",
    "chemicals", "harsh", "non", "toxic", "compact", "sized", "perfectly",
    "tiny", "discreet", "versatile", "placement", "placements", "wrist",
    "finger", "collarbone", "ankle", "behind", "ear", "neck", "shoulder",
    "forearm", "bicep", "chest", "back", "hand", "foot", "size", "sizes",
    "inch", "inches", "small", "medium", "large", "extra", "hour", "day",
}


def clean(s):
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = re.sub(r"<[^>]+>", " ", str(s)).lower()
    return re.sub(r"\s+", " ", s).strip()


def main():
    df = pd.read_csv(DESC_CSV)
    col = "description" if "description" in df.columns else "description_text"
    texts = (df["title"].fillna("").astype(str) + " " + df[col].fillna("").astype(str)).map(clean)
    titles = df["title"].fillna("").astype(str).tolist()

    kb = pd.read_csv(KB_CSV)
    kb["status"] = kb["status"].astype(str).str.lower()
    known = set()
    for _, r in kb.iterrows():
        for c in ("term", "synonyms", "hindi", "variants", "parent"):
            v = r.get(c, "")
            if str(v).strip() and str(v).lower() != "nan":
                for a in str(v).split("|"):
                    if a.strip():
                        known.add(a.strip().lower())

    n = len(texts)
    wf, pf = {}, {}
    wex, pex = {}, {}
    for t, title in zip(texts, titles):
        words = WORD_RE.findall(t)
        seen_w, seen_p = set(), set()
        for w in words:
            if len(w) <= 3 or w in ENGLISH_STOP_WORDS or w in BOILERPLATE:
                continue
            if w in known or w.isdigit():
                continue
            if w not in seen_w:
                seen_w.add(w)
                wf[w] = wf.get(w, 0) + 1
                wex.setdefault(w, []).append(title)
        for a, b in zip(words, words[1:]):
            if (len(a) <= 2 or len(b) <= 2 or a in ENGLISH_STOP_WORDS
                    or b in ENGLISH_STOP_WORDS or a in BOILERPLATE or b in BOILERPLATE):
                continue
            ph = f"{a} {b}"
            if ph in known or "tattoo" in ph.split():
                continue
            if any(x.isdigit() and len(x) < 4 for x in (a, b)):
                continue
            if ph not in seen_p:
                seen_p.add(ph)
                pf[ph] = pf.get(ph, 0) + 1
                pex.setdefault(ph, []).append(title)

    rows = []
    for w, c in wf.items():
        # frequent-but-not-template: seen in >=3 products and <40% of corpus
        if c >= 3 and c <= 0.4 * n:
            rows.append({"candidate": w, "kind": "word", "n_products": c,
                         "examples": ", ".join(wex[w][:4])})
    for ph, c in pf.items():
        if c >= 3 and c <= 0.4 * n:
            rows.append({"candidate": ph, "kind": "phrase", "n_products": c,
                         "examples": ", ".join(pex[ph][:4])})
    out = pd.DataFrame(rows).sort_values(
        by=["n_products", "candidate"], ascending=[False, True]).reset_index(drop=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"products mined: {n}")
    print(f"candidates: {len(out)} ({int((out['kind'] == 'word').sum())} words, "
          f"{int((out['kind'] == 'phrase').sum())} phrases)")
    print(out.head(60).to_string())


if __name__ == "__main__":
    main()
