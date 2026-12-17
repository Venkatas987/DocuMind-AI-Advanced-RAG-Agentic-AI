# ADR-004: Why `all-MiniLM-L6-v2` and `600 / 100` Chunking with Table Titles

## Status
Accepted

## Context
We benchmarked three free local `sentence-transformers` models (`all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, `intfloat/e5-small-v2`) and three chunking configurations (`600/100`, `900/150`, `1200/150`, plus table-title prefixing) on the `dev` split (`n=51`).

## Decision
Keep **`all-MiniLM-L6-v2`** (384-d) and switch default chunking to **`chunk_size=600`, `chunk_overlap=100`** with **`[Table: <section>]` title prefixing**.

## Measured Dev Evidence (`v3.0-real34`, `dev`, `n=51`, FlashRank `k=15`)
- **Embedding models (at 900/150):**
  - `all-MiniLM-L6-v2`: Hit@5 = `0.8235`, MRR = `0.7271`, nDCG@5 = `0.8757`
  - `BAAI/bge-small-en-v1.5`: Hit@5 = `0.7843`, MRR = `0.7173`, nDCG@5 = `0.8548`
  - `intfloat/e5-small-v2`: Hit@5 = `0.8039`, MRR = `0.7173`, nDCG@5 = `0.8586`
  - *Note:* No clear winner between embedding models; differences are within noise (`n=51`), so we kept the simpler `all-MiniLM-L6-v2`.
- **Chunking & table titles:**
  - `chunk_900_150`: Hit@5 = `0.8235`, MRR = `0.7271`, nDCG@5 = `0.8757`, p50 = `2328.56 ms`
  - `chunk_600_100`: **Hit@5 = `0.8431`, MRR = `0.7484`, nDCG@5 = `0.9302`**, p50 = `1792.62 ms`
  - `chunk_1200_150`: Hit@5 = `0.8627`, MRR = `0.7229`, nDCG@5 = `0.8775` (lower MRR/nDCG)
  - `chunk_900_150_table_title`: MRR improved `0.7271 -> 0.7408`
