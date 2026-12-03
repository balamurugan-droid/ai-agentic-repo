# Desk (Agentic AI Engineering challenges)

Customer-operations assistant for the fictional Meridian Supply Co. Built progressively, one tagged challenge at a time.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env   # then edit; .env is gitignored
```

## Seed data (synthetic, shared by all challenges)
```bash
python scripts/make_seed.py   # regenerates catalog.csv, orders.db, seed/*.json (deterministic) and checks emails/policies
```
- `catalog.csv`: 195 products (SKUs like `MS-VLV-0200`, prices in INR, stock, hazmat flag, specs)
- `orders.db`: SQLite with `customers`, `orders` (500, `MS-10001`..`MS-10500`, Sep-Nov 2026) and `order_lines`
- `policies/`: 12 hand-written policy docs (4 tables; `returns.md` and `returns-and-exchanges-2026.md` contradict each other)
- `emails/`: 30 hand-written customer emails, some messy (multi-intent, products in words, typos, fake IDs)
- `seed/planted_mismatches.json`: the 10 planted pricing mismatches. `seed/manifest.json`: other ground truth.
  These are answer keys for later challenges, so don't give them to the agent.

## Challenge 1
```bash
desk ask "Explain AWS IAM in three simple sentences."
desk ask --provider azure "What is the capital of France?"
DESK_SIMULATE_FAILURE=429 desk ask "hi"   # retries 3x, then fails clearly
```
Primary provider: Bedrock (Converse API). Secondary: Azure Responses API.

## Challenge 2
```bash
desk chat                         # interactive, streaming, keeps history
desk chat --window-tokens 2000    # smaller sliding window
desk chat --no-pin                # don't pin the first turn when the window slides
```
In chat: `/reset`, `/save <name>`, `/load <name>`, `/help`, `/exit`. Sessions are JSON in `sessions/` (gitignored).
Each turn prints tokens in/out, time to first token, cost, a running session total and what the window sent.

## Challenge 3
```bash
desk extract                       # all emails/ -> results.jsonl (valid) + needs_review.jsonl (failed after 2 repairs)
desk extract --only email_03       # one email
desk extract-eval --verbose        # field-level accuracy vs labels/extraction_gold.jsonl (15 hand labels)
desk extract-skus                  # check filled SKUs against catalog.csv
DESK_SIMULATE_BAD_EXTRACTION=1 desk extract --only email_01   # demo the repair loop
```
Schema: `src/desk/extract/schema.py`. Bedrock structured outputs enforce the shape; Pydantic enforces the rules.

## Challenge 4
```bash
desk ingest                                   # policies/ -> index/ (FAISS + chunks.jsonl); safe to re-run
desk ask --debug "Who must approve a refund of 7,500 rupees?"   # answer with [file.md#n] citations + scores
desk ask --no-rag "..."                       # plain model call (Challenge 1 behaviour)
desk chat --rag --debug                       # chat answered from the policy index
python scripts/ch04_retrieval_probe.py        # file-level hit@1 / hit@4 on 14 questions
```
## Challenge 5
```bash
desk ingest                         # structured chunks (policies by section, catalog by product) + catalog
desk rag-eval --check               # validate the golden set (eval/rag_golden.jsonl) against the files
desk rag-eval                       # ablation: recall@5 / MRR after each technique -> eval/out/ablation.md
desk rag-eval --answers             # answers + LLM-judged faithfulness -> eval/out/answers.jsonl
desk ask --debug "What is MS-VLV-0200 and what does it cost?"   # per-stage scores: dense | bm25 | rrf | rerank
desk ask --no-rerank --no-hybrid "..."                          # switch steps off to compare
```
Kept recipe: structure-aware chunks + hybrid BM25/dense (RRF) + cross-encoder rerank (20 -> 5) + query rewriting,
plus an answer rule for conflicting documents (follow the later effective date and say so).

Embeddings run locally (fastembed, BAAI/bge-small-en-v1.5) because the hackathon IAM user can't invoke Bedrock
embedding models. Set `DESK_EMBED_MODEL=amazon.titan-embed-text-v2:0` to use Bedrock if access is granted.
