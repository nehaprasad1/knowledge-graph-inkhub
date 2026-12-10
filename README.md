# knowledge-graph-inkhub

Knowledge graph pipeline for Shopify InkHub tattoo catalog. Cleans raw product tags/collections and builds a structured wiki + knowledge base for AI search, tagging, and recommendations.

## Pipeline

```
shopify_inkhub_data.csv
  -> summarize_tags.py -> terms_for_ai.txt / terms_for_ai.csv / terms_batch_*.txt / unique_tags.csv
  -> build_wiki.py -> wiki.csv
  -> build_knowledge_base.py -> kb/knowledge_base.csv
```

## Files

| File | Purpose |
|------|---------|
| `p.py` | Loader for `shopify_inkhub_data.csv`, cleans `tags` / `collections` |
| `summarize_tags.py` | Summarise product data by tag for AI wiki writing (pandas + stdlib) |
| `build_wiki.py` | Build `wiki.csv` from `terms_batch_*.txt`, stdlib only. Classifies placement, audience, style, mood, theme |
| `build_knowledge_base.py` | Convert `wiki.csv` into `kb/knowledge_base.csv` (pandas) |
| `task.py` | Audit rows with missing tags/collections, exports txt + csv + excel cases |
| `nb.ipynb` | Notebook for exploration |
| `shopify_inkhub_data.csv` | Raw Shopify export (source) |
| `wiki.csv` | Intermediate wiki: `label,meaning,type,theme,same_as,hindi,related,count,examples,notes` |
| `kb/knowledge_base.csv` | Final KB: `term,group,parent,synonyms,hindi,variants,count,status,note` |
| `terms_batch_*.txt` | 12 batched term files for AI processing |
| `terms_for_ai.txt` / `.csv` | Ranked tag summaries, e.g. `full body \| 685 tattoos \| ...` |

## Quickstart

Requirements: Python 3.9+, pandas (`pip install pandas openpyxl`)

```bash
# 1. Summarise tags
python summarize_tags.py

# 2. Build wiki from batches
python build_wiki.py

# 3. Build final knowledge base
python build_knowledge_base.py

# 4. Audit missing tags / collections
python task.py
```

## Notes

- `shopify_inkhub_data.csv` is the single source of truth, outputs are regenerated.
- Hindi aliases (e.g. `om|ॐ`, `mahadev|महादेव`) are maintained in `build_wiki.py` `HINDI` map.
- Junk/promo tags (`b1g1`, `sale`, `trending`, `products above...`) are filtered during wiki build.
