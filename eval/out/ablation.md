# Challenge 5 ablation

| step | recall@5 | MRR | general | table | sku | catalog | followup | contradiction | multi |
|---|---|---|---|---|---|---|---|---|---|
| 0 baseline (fixed 500-token chunks, dense only) | 0.944 | 0.786 | 1.00 | 1.00 | 0.67 | 1.00 | 0.80 | 1.00 | 1.00 |
| 1 + structure-aware chunking | 0.833 | 0.751 | 0.94 | 0.83 | 0.33 | 1.00 | 0.60 | 1.00 | 1.00 |
| 2 + hybrid BM25 (RRF) | 0.847 | 0.799 | 0.94 | 0.83 | 0.67 | 1.00 | 0.60 | 1.00 | 0.50 |
| 3 + rerank (cross-encoder 20 -> 5) | 0.944 | 0.861 | 1.00 | 1.00 | 1.00 | 1.00 | 0.60 | 1.00 | 1.00 |
| 4 + query rewriting | 0.972 | 0.901 | 1.00 | 1.00 | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 |
| 5 + prefer latest effective date | 0.972 | 0.868 | 1.00 | 1.00 | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 |

36 answerable questions, k=5. Category columns are recall@5. Query-rewrite LLM cost: in=2094 out=343 ~$0.0114. Run time 102s.

Misses in the final step (5 + prefer latest effective date):
- q32 [followup] recall 0.00, query 'MS-VLV-0200 2 inch brass ball valve warranty', retrieved ['catalog.csv#MS-VLV-0200', 'catalog.csv#MS-VLV-0201', 'catalog.csv#MS-VLV-0203', 'catalog.csv#MS-VLV-0202', 'catalog.csv#MS-VLV-0206']
