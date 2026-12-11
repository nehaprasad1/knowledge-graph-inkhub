"""Flip 11 shop-bucket wiki labels to junk; keep genuine ipl/ipl 2025/halloween."""
import pandas as pd

JUNK = ["recents", "bundles", "final pack", "influencer's collection",
        "christmas collection", "ipl collection", "ipl tattoo 2025",
        "influencer", "preorder", "trending tattoo", "this week"]
KEEP = ["ipl", "ipl 2025", "halloween"]
JUNK_MEANING = ("A shop or offer tag used for filtering and promotions, "
                "not describing the artwork itself.")

w = pd.read_csv("wiki.csv", dtype=str, keep_default_na=False).fillna("")
for t in JUNK:
    m = w["label"].str.lower() == t.lower()
    assert m.sum() == 1, f"expected 1 wiki row for {t!r}, found {m.sum()}"
    w.loc[m, "type"] = "junk"
    w.loc[m, "theme"] = ""
    w.loc[m, "meaning"] = JUNK_MEANING
for t in KEEP:
    assert (w["label"].str.lower() == t.lower()).sum() == 1, f"keeper missing: {t}"
w.to_csv("wiki.csv", index=False)
print(f"flipped {len(JUNK)} labels to junk; kept: {KEEP}")
