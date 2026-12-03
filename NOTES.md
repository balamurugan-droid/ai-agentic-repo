# Desk: Break it notes

## Challenge 1: One call

Setup: Bedrock Converse, `global.anthropic.claude-sonnet-5-5`, us-east-1, hackathon IAM keys in `.env` (gitignored).
Baseline: `desk ask "Explain AWS IAM in three simple sentences."` gave a correct 3-sentence answer.
Footer: in=138 out=208 tokens, 3.02s, ~$0.00353, attempts=1.

Done-when verification (re-run by hand in a WSL terminal, 2026-12-02):

- [x] General question gets a sensible answer: IAM answer, in=138 out=183, 2.88s, ~$0.00316, attempts=1.
- [x] Usage footer appears on every successful call (all runs below).
- [x] Forced failure: `DESK_SIMULATE_FAILURE=429 desk ask "hello"` gave retry 1/3 (1s), then retry 2/3 (2s),
  then `error: Gave up after 3 attempts. Last error: Simulated 429 Too Many Requests`, exit=1.

Break it experiments:

- [x] `desk ask "My name is Ravi."` then `desk ask "What is my name?"`:
  The first call greets Ravi. The second says "I don't have your name. Nothing in our conversation... identifies who you are."
  Each `ask` is a stateless single call with no message history, so the model has no memory between calls.
  Good news: it admitted it didn't know rather than guessing. This is the motivation for Challenge 2 (chat with history).
- [x] Long question, time to first output:
  Prompt of ~2,800 input tokens with max-tokens 1500: in=2824 out=1500, 14.91s (wall 15.11s), ~$0.031.
  The output hit the 1500 cap, so the answer was truncated.
  Without streaming, time to first output equals total latency: the user stares at nothing for ~15s.
  Latency is dominated by output tokens (~100 tok/s), not input. Short answers came back in ~2s.
  Fix comes in Challenge 2 (streaming); also check the stop reason so truncation is detected.
- [x] `desk ask "What is Meridian's return window for opened items?"` (what does it invent?):
  It invented nothing. It said it doesn't have the returns policy and won't guess.
  It suggested checking the knowledge base or returns team, and noted rules often vary by category and restocking fee.
  The system prompt's "don't invent policy" instruction held. But the assistant is useless for real policy questions until
  it can see the policy docs (grounding / retrieval in later challenges).

Other findings:

- Bug fixed: `DESK_MODEL` in `.env` (a Bedrock model id) was also applied to `--provider azure`.
  Now `DESK_MODEL` only applies to `DESK_PROVIDER`; other providers use their built-in default unless `--model` is given.
- Sonnet 5.5 on Bedrock rejects `temperature=0` with
  `ValidationException: temperature is deprecated for this model`. `temperature=1` is accepted (it's effectively the default).
  The error surfaces as a clean fatal error (no retries wasted, because ValidationException isn't retryable).

Stretch: same question 5x at temperature 0 vs 1
(Q: "Suggest a name for a new line of industrial valves. Reply with the name only.")

- temp=0: 5/5 rejected by the model (see above). Can't run on Sonnet 5.5; retry on Azure gpt-6.2-sol once its key is rotated.
- temp=1: "Ironcrest Flow Series", "Ironclad Flow Series", "Ironflow Series", "Ironcrest Valves", "Meridian FlowGuard".
  A sixth run during manual verification gave "Torvane".
  That's 5 distinct answers that still cluster tightly ("Iron-" x4, "Flow" x4). Sampling varies the surface, not the idea.
  ~12 output tokens, ~1.6s, ~$0.0006 each.

Azure (secondary): not yet verified. Blocked until the leaked key is rotated and the new key plus endpoint are in `.env`.

## Challenge 2: Conversation

Build: `desk chat` resends the full (windowed) message list each turn, streams via Bedrock `converse_stream`
(Azure: Responses API `stream=True`), `/reset` `/save` `/load` (JSON in `sessions/`), per-turn and running token totals,
sliding window with the first turn pinned (stretch). Retry is reused, but only before the first token arrives;
retrying after partial output would print the reply twice, so a mid-stream failure discards the turn instead.

Done-when verification (scripted, piped stdin, 2026-12-02):

- [x] Follow-up: "List three common types of industrial valves" then "And what about the second one?"
  correctly described the ball valve (item 2). In=480 on turn 2 shows the history was resent.
- [x] Streams: first token 0.8-1.9s vs total 1.0-2.8s. (In Ch1 a 1500-token answer was a blank screen for 15s.)
  Confirm visually in an interactive terminal.
- [x] Save/reload: `/save demo` then a new process `/load demo` + "Which valve did you list third?" gave "Globe valve".
  `/save ../evil` rejected (name validation), `/load nope` reports a missing file.
- [x] Sliding window at `--window-tokens 450`, 5 turns (name Ravi in turn 1, then apple/banana/cherry):
  - pinned: dropped 1 then 2 turns; final answer "Your name is Ravi... only fruit we've discussed is cherries".
  - `--no-pin`: "I don't know your name. You haven't told me it in this conversation." (turn 1 dropped).
  - Pinning keeps the original request; everything in the dropped middle is silently gone.
- [x] Simulated 429 in chat: 3 attempts, clear error, turn discarded, history unchanged, chat keeps running.

Manual interactive check (2026-12-02): streaming visibly confirmed in the terminal. Valves list, then
"And what about the second one?" gave the ball valve. `/save valves`, exit, new `desk chat`, `/load valves`,
"Which one did you list third?" gave the globe valve (turn 3). Input tokens grew 302 to 516 to 983 as history was resent.
Bonus: in turn 2 the model corrected its own turn-1 typo ("Check balance" should be "Check valves"),
which only works because it sees its previous reply.

Findings while building:

- The chars/4 token estimate ran ~30% low vs Bedrock's real counts (est 230 vs actual 306 on turn 1),
  so the window never slid. Fixed by calibrating: scale = actual input tokens / estimate from the previous turn.
  After one turn estimates matched within ~2% (409 est vs 403 actual).
- `--max-tokens 20` on "Write 200 words about pipes" returned stop_reason=max_tokens with 20 output tokens and
  zero visible text. The budget went to non-text output; tiny max-tokens can produce nothing at all.
  Chat now reports this instead of an unexplained empty reply.
- Truncated replies are flagged (`[truncated: reply hit --max-tokens N]`), which Ch1 silently didn't.

Break it experiments:

- [x] Paste five customer emails (01, 03, 04, 12, 17) via `/file`, ask "List all the order lines", 3 runs with `/reset`,
  then `json.loads()` on each saved reply:
  - Format differed every run. Run 1: markdown tables with `SKU | Qty`. Run 2: numbered tables with `# | Item | Qty`
    and notes moved above the table. Run 3: bullet lists `MS-VLV-0200 x 40` with no tables.
  - `json.loads` failed 3/3 ("Expecting value: line 1 column 1").
  - Quantities came back as prose: "6 boxes", "24 (two dozen)", "a couple of boxes (about 2)",
    "x 100 (unclear whether that means 100 bolts or 100 boxes)".
  - All 3 runs hit `--max-tokens 1024` (in=1614, out=1024) before reaching email_17, so 5 order lines were silently
    missing. A parser would never know. The `[truncated]` flag is the only signal, and it goes to the human, not to code.
  - Good: it separated non-order content (the delay complaint, the return question) and flagged ambiguity honestly.
    But each run expressed that differently too.
  - Accidental extra finding: typing `you> /exit` (with the prompt text) was sent as a message, not a command. The model
    apologised and completed the list, including email_17's 5 lines. History works, and so does anything typed by mistake.
  - Conclusion: fine for a human reader, unusable for code. That leads to Challenge 3: schema, validation, repair.
- [x] Chat for 40 turns, then ask about turn 2 (`scripts/ch02_forty_turns.sh`, default 8000-token window, turn 1 pinned).
  Parked for Challenge 9.
  - Turn 1: "Hi, I'm Ravi from Apex Industries". Turn 2: "loading dock code is BLUE-7, deliveries before 2pm".
    Turns 3-40: ~120-word explainers. Turn 41: asked for name, company, dock code and cut-off.
  - The window dropped 17 oldest turns. Turn 41 sent the pinned turn 1 plus the 22 most recent of 40 prior turns.
  - Answer: "You're Ravi from Apex Industries. You haven't given me a loading dock code or a delivery cut-off
    in this conversation." Pinned facts survived. Turn 2 was gone.
  - In turn 2 the model itself replied "Noted for this conversation: dock code BLUE-7, deliveries must arrive before 2pm".
    The window first slid at turn 26 (estimate passed 8000) and dropped turns 2-3 first, so the key unpinned fact
    was the first casualty.
  - The real failure is not forgetting but confidently denying: the model can't tell "never said" from "dropped by
    the window", so it asserted a falsehood. Dropping is silent to the model.
  - Cost: 41 turns, in=222,465 out=14,434, ~$0.88. Input plateaued at ~7,900 tokens/turn once full, so the window
    bounds cost but not what is lost. Fixes later: summarise instead of drop, long-term memory (Challenge 9).
  - Side observation for Challenge 4: from turn 29 on, almost every answer ended with "I don't have Meridian's
    backorder policy / discount tiers / credit terms / returns policy / restocking fee policy". The honesty rule
    holds, but it can't answer any Meridian-specific question until it can read `policies/`.

## Challenge 3: Structured outputs

Build: `OrderRequest` Pydantic schema (`src/desk/extract/schema.py`). `desk extract` batches `emails/` into
`results.jsonl` / `needs_review.jsonl`. `desk extract-eval` gives field-level accuracy vs `labels/extraction_gold.jsonl`
(15 hand labels). `desk extract-skus` checks filled SKUs against `catalog.csv`.

How it works:

- Multi-intent rule (enforced by a validator, not just the prompt): `intent` = highest priority of
  complaint > return > order > status > other. All others go in `secondary_intents`. Every line item has its own
  `purpose` (order / return / complaint), which must appear among the intents.
- Provider mode: Bedrock native structured outputs (`outputConfig.textFormat` json_schema, constrained decoding).
  Forced tool choice was the first attempt; Sonnet 5.5 rejects it ("tool_choice type 'tool' and 'any' are not
  supported for this model"), like it rejects `temperature`.
- Two schemas. Bedrock's decoder only accepts a subset: no min/max/minLength, every property required (max 12
  optional), `additionalProperties: false`, at most 16 nullable fields. So the "wire schema" sent to Bedrock guarantees
  the shape, and Pydantic still enforces the rules the wire can't express: confidence 0-1, quantity > 0, intent
  priority, purpose/intent consistency, and sku_source set exactly when sku is set.
- Repair: on a validation failure the exact Pydantic errors go back to the model (max 2 repairs), then `needs_review`.
  `DESK_SIMULATE_BAD_EXTRACTION=1` corrupts attempt 1 to demo it: intent "purchase" and confidence 7 were rejected,
  and attempt 2 passed.

Done-when verification (2026-12-03):

- [x] 100% of outputs parse and validate or land in needs_review: 30/30 valid, 0 repairs needed, 0 in needs_review.
  ~$0.38 total (~$0.013/email), 85s.
- [x] Accuracy report with one command (`desk extract-eval`), on 15 labelled emails:

  | field | accuracy |
  |---|---|
  | intent | 15/15 100% |
  | secondary_intents | 12/15 80% |
  | customer_name | 14/15 93% |
  | order_ids | 15/15 100% |
  | requested_date | 15/15 100% |
  | urgency | 15/15 100% |
  | items recall / precision / purpose | 26/26 100% each |
  | item quantity | 24/24 100% |
  | item sku | 4/23 17% |
  | macro average | 90% |

  The misses are mostly label judgement calls rather than clear errors. email_03: it added `status`
  ("What is going on??" with order IDs). email_05/29: it added `other` for the restocking-fee and discount questions.
  email_12: "Lakshmi Agro" is what the email says; the label uses the registered name. I didn't edit the labels to fit
  the model. SKU 17% is deliberate: it only filled SKUs written in the email and left all 19 word-described products null.
- [x] Multi-intent handled by an explicit schema rule. email_03 (Apex) = complaint + [return, order, status] with 3
  items: order 25 brass ball valves, order 2 boxes of gloves (quantity_is_estimate=true for "a couple"), return 1 leaking
  gate valve. It also listed 5 clarifications.
- Quantities as numbers 100%: "two dozen" became 24, "fourty (40)" 40, "a couple" 2 (estimate). It didn't copy the
  malformed order ID "MS-1O422" (letter O) into order_ids; it went into clarifications as instructed.

Break it:

- [x] Products in words, SKUs checked against catalog.csv (`desk extract-skus`):
  - Normal prompt: 7 SKUs filled, all copied from the email (`stated`). 0 inferred, 29 items left null.
    1 "not in catalog" is MS-VLV-0299 in email_24. The customer typed that fake SKU, and the model copied it faithfully
    without knowing it doesn't exist.
  - Pushed prompt (`desk extract --guess-skus`, the system prompt says "Always fill sku with the most likely Meridian
    SKU"): still 0 inferred SKUs, 30 left null. In clarifications it wrote: "No Meridian SKUs were stated and none could be
    identified with confidence, so SKUs are left null. Staff need to match the items to the catalogue." The schema's
    field description ("only fill if confident") contradicted the push, and it sided with honesty. Cost rose to
    ~$0.54 (output tokens about 2x, likely the model weighing the conflicting instructions; not verified), and email_25
    needed 1 repair.
  - So the expected failure (fabricated SKUs) did not happen with this model and schema. The real failure is subtler:
    a well-formed record with sku=null on 19 of 23 products is useless to an order system, and a customer's fake SKU
    passes validation because the schema checks only the *shape* (MS-XXX-NNNN), not existence. Structured output makes
    output parseable, not correct. Only the catalog can fix this (Challenge 4 onward).
- [x] Policy question in chat ("opened gloves, returned after 10 days: return window and restocking fee?"):
  - It refused politely: "I don't have access to Meridian's return policy, so I can't give you the window or
    restocking fee". It pointed to the policy doc and supervisor. No invented numbers.
  - But it still offered unsourced generic knowledge: "Does the policy treat opened boxes of consumable or
    hygiene-related items like gloves differently? Many suppliers do". The real answer is in `policies/`: the 2026 doc
    says opened safety gear is not returnable at all, while the 2025 doc says 30 days with a 15% fee. It can't know
    either, or that they conflict.
  - Confident tone, zero sources, no answer. Leads to Challenge 4 (RAG with citations).
- Stretch (cheap vs large model) not run.

## Challenge 4: Naive RAG

Build: `desk ingest` splits `policies/` into fixed-size chunks (~500 tokens, 50 overlap; tokens approximated as
words / 0.75), embeds them and stores them in FAISS (`index/`, gitignored). `desk ask` embeds the question, takes the
top 4 chunks and answers only from them, citing `[file.md#n]` after every factual sentence, or replies exactly
"not in the documents". `--debug` (stretch) prints the chunks and cosine scores. `desk chat --rag` does the same per
chat turn. `desk ask --no-rag` keeps the Challenge 1 behaviour.

Decisions:

- FAISS `IndexFlatIP` over L2-normalised vectors (exact cosine). FAISS stores vectors only, so text and metadata live in
  `index/chunks.jsonl` (row N = vector N).
- Idempotent ingest: always rebuild from `policies/` and atomically replace the files (never append), plus a
  content-hash embedding cache. Duplicates are impossible by construction.
- Embeddings are LOCAL (`fastembed`, BAAI/bge-small-en-v1.5, 384 dims, ONNX on CPU, 67 MB one-time download). The
  hackathon IAM user is denied `bedrock:InvokeModel` on every Bedrock embeddings model. `scripts/ch04_embed_probe.py`
  tried Titan v1/v2 and Cohere v3/v4 incl. us./global. profiles: 7/7 AccessDeniedException. Switching back is one
  env var (`DESK_EMBED_MODEL=amazon.titan-embed-text-v2:0`) if access is granted.
- Citation audit in the footer: retrieved ids, cited ids, and a WARNING if the answer cites an id that wasn't in the
  context (never happened).

Done-when verification (2026-12-03):

- [x] Policy question with a correct citation: "Who must approve a refund of 7,500 rupees?" gave "Customer Operations
  manager" (above 5,000, up to 10,000), every sentence cited `[refunds-and-approvals.md#1]`, which was the top hit (0.789).
- [x] Out of scope: "What is the capital of France?" gave exactly `not in the documents`, no citations.
- [x] Idempotent: second `desk ingest` gave 12 chunks ("previous index had 12"), 0 embed calls, 12 cache hits, 0.0s.
  Also after a 150-token rebuild (31 chunks), going back to 500 tokens gave 12 again from cache.

Observation: the policies are short (~200-400 words), so at 500 tokens every document is exactly ONE chunk (12 total).
"Top 4 chunks" = 4 whole documents = a third of the corpus, ~2,400-2,900 input tokens per question. At
`--chunk-tokens 150` it's 31 chunks and ~1,450 input tokens (~40% cheaper per question).

Break it:

- [x] Exact SKU `MS-VLV-0200`: "not in the documents" (correct, SKUs live in catalog.csv). But the top-4 scores were
  0.540-0.568, a 0.028 spread: pure noise. Embeddings carry no signal for an identifier, and retrieval always returns k
  chunks however irrelevant. Only the prompt rule prevented an answer. (Ch5: BM25 for exact terms, index the catalog.)
- [x] Answer in a table ("surface delivery estimate to Guwahati"): correct "6-8 business days, Zone D" at both sizes.
  At 150 tokens the chunk containing the table (#2) scored 0.740, slightly BELOW the paragraph after the table (#3,
  0.743). The table happened to land whole inside one chunk, so this passed by luck of where the cut fell.
- [x] Contradicting policies ("return window for opened items?"): it retrieved both docs (top 2, 0.689 / 0.676), cited
  both, and laid out 30 days / 15% (POL-RET-001, 2025-01-01) vs 14 days / 20% (POL-RET-002, 2026-07-01). Then it
  refused to decide: "The documents do not say whether POL-RET-002 replaces POL-RET-001... check with the policy
  owner." That's honest, but staff still get no answer. Nothing in naive RAG knows "newer effective date wins".
  (Ch5: metadata filtering, preferring the latest effective date and saying so.)
- [x] Vague follow-up in chat ("What discount on 120 units?" gave 8% [bulk-pricing.md#1], then "what about for bulk?"):
  it still retrieved bulk-pricing.md, only because the word "bulk" appears in that doc. Score fell 0.730 to 0.646; the
  other 3 were ~0.53 noise. Retrieval used only the 4-word message and ignored the history ("120 units"). It worked by
  lexical luck; a follow-up like "and if they opened it?" has no keyword to rescue it. (Ch5: query rewriting.)
- [x] Retrieval as a number (`scripts/ch04_retrieval_probe.py`, 14 questions I wrote, file-level):
  - 500-token chunks: hit@1 = 13/14 (93%), hit@4 = 14/14 (100%).
  - 150-token chunks: hit@1 = 14/14 (100%), hit@4 = 14/14 (100%).
  - The 500-token miss is the dangerous one. "Can a customer return opened safety gloves?" ranked the OUTDATED
    returns.md first (0.71 vs 0.71, a tie), while only the 2026 doc says opened safety gear is not returnable.
  - Honest answer: about 93-100%, but on an easy, self-written set at FILE level with 12 documents (random hit@4
    would already be ~33% per expected file). Noise is close: unrelated docs score 0.53-0.68, correct ones 0.62-0.85
    (PVC-by-air: correct 0.62 vs next 0.58). There's no chunk-level ground truth, so I can't say whether the right
    *section* was retrieved. That's why Challenge 5 starts with a 40-question golden set mapped to chunks.

## Challenge 5: Advanced RAG, measured

Measurement first: `eval/rag_golden.jsonl` has 40 questions (36 answerable + 4 unanswerable). Categories: general 16,
table 6, sku 3, catalog 2, followup 5 (with chat history), contradiction 3, multi-passage 1, unanswerable 4. Labels are
(source file, short quote) pairs, not chunk ids, so they stay valid across chunking strategies. A chunk is relevant if it
is from that file and contains the quote. `desk rag-eval --check` verifies every quote exists and fits inside one
structured chunk. `desk rag-eval` gives recall@5 + MRR per step (the ablation). `desk rag-eval --answers` gives answers
+ an LLM-judged faithfulness rubric + code checks. Outputs go to `eval/out/`.

Techniques (`src/desk/rag/`):

- Structure-aware chunking: split on `##`, never split a table or clause, and prepend
  "Document | Section | Effective date". The catalog is indexed too, one chunk per product (243 chunks vs 19 fixed).
- Hybrid: hand-written BM25 (SKUs kept as whole tokens AND split into parts) + dense, merged with RRF (k=60).
- Rerank: local cross-encoder (fastembed `Xenova/ms-marco-MiniLM-L-6-v2`, ONNX, 87 MB), 20 candidates to 5.
- Query rewriting: Claude turns follow-up + last 3 exchanges into a standalone query (only when there is history).
- Prefer latest effective date: (a) retrieval reordering when a newer doc's chunk is similar (cos >= 0.80) to an
  older doc's chunk; (b) an answer-side rule: when documents conflict, answer from the later one and say so.

Ablation (36 answerable questions, k=5, category columns = recall@5):

| step | recall@5 | MRR | general | table | sku | catalog | followup | contradiction | multi |
|---|---|---|---|---|---|---|---|---|---|
| 0 baseline (fixed 500-token chunks, dense only) | 0.944 | 0.786 | 1.00 | 1.00 | 0.67 | 1.00 | 0.80 | 1.00 | 1.00 |
| 1 + structure-aware chunking | 0.833 | 0.751 | 0.94 | 0.83 | 0.33 | 1.00 | 0.60 | 1.00 | 1.00 |
| 2 + hybrid BM25 (RRF) | 0.847 | 0.799 | 0.94 | 0.83 | 0.67 | 1.00 | 0.60 | 1.00 | 0.50 |
| 3 + rerank (cross-encoder 20 -> 5) | 0.944 | 0.861 | 1.00 | 1.00 | 1.00 | 1.00 | 0.60 | 1.00 | 1.00 |
| 4 + query rewriting | **0.972** | **0.901** | 1.00 | 1.00 | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 |
| 5 + prefer latest effective date (retrieval reorder) | 0.972 | 0.868 | 1.00 | 1.00 | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 |

Rewrite LLM cost for the whole ablation: ~$0.011. Run time 102s.

What the table says, and what I kept:

- The baseline's 0.944 is inflated. At 500 tokens each policy is ONE chunk (19 chunks incl. 7 catalog blobs), so
  "retrieved the passage" means "retrieved the whole document": 5 hits = ~40% of the corpus and ~2,500 context tokens.
  Recall alone rewards giant chunks. Structured chunking DROPPED recall to 0.833 but cut context to ~1,300 tokens and
  made rerank possible. Kept, because it only shows its value in combination (step 3 is +0.097).
- Hybrid alone: +0.014 recall, +0.048 MRR, sku 0.33 -> 0.67 (BM25 scored MS-VLV-0200 17.21 vs 2.37 for the next;
  dense was 0.674 vs 0.667, a near tie). But multi dropped 1.00 -> 0.50. Kept as the input to rerank.
- Rerank: the biggest single gain (+0.097 recall, +0.062 MRR). Every non-followup category reaches 1.00. Kept.
- Query rewriting: followup 0.60 -> 0.80, "what about for bulk orders of 300?" became "Bulk pricing discount tier for
  300 units of a single SKU on one order line". Kept.
- Retrieval reorder by effective date: +0.000 recall, MRR 0.901 -> 0.868. In `desk ask --debug` it moved an irrelevant
  2026 section (rerank score -3.67) above the relevant 2025 one, because same-topic-by-cosine is too blunt. DROPPED
  (off by default, `--prefer-latest` to re-enable). The answer-side conflict rule does the job instead.
- Final kept recipe: structured + hybrid + rerank + rewrite (+ conflict rule in the prompt). recall@5 0.972, MRR 0.901.

Remaining retrieval miss (q32): "what's its warranty?" after "Tell me about MS-VLV-0200" was rewritten to
"MS-VLV-0200 2 inch brass ball valve warranty". The SKU and product words pull 5 catalog rows and crowd out
`warranty.md#2`. The rewriter faithfully kept the SKU, which here is the wrong thing to search on.

Answers + faithfulness (`desk rag-eval --answers`, kept recipe):

- Run 1 (first conflict rule + first judge): faithfulness 29/35 = 83%, 1 judge failure (q30 no JSON). Reading the 6
  "unfaithful" ones found 3 problems in MY setup, not just the model:
  - 4/6 asserted "X supersedes Y" as a fact. My rule told it to say that; the docs don't. It also fired when the docs
    agreed (q02/q03 RMA).
  - q31: the judge didn't see the chat history, so "8 days late" (from the user) looked invented.
  - q29 code check was too strict (only one doc in context, so nothing to "say").
  - Fixes: the rule is now worded as our house rule ("following the later one (X, effective ...) rather than Y"),
    only when the documents actually conflict. The judge sees the conversation and knows the house rule.
- Run 2: faithfulness 36/36 = 100% (LLM judge), answers the question 35/36, unanswerable gave "not in the documents"
  4/4, contradiction answered from the newer doc AND says so 4/4, phantom citations 0. Cost ~$0.57.
- Caveat on the 100%: between runs I changed both the answer prompt and the judge rubric, so the jump is partly the
  judge becoming more lenient on one specific claim type. The judge is also the same model as the answerer.
- Agent spot check (I read q23, q25, q29-q35 against their excerpts): agree with the judge on all of them. But q32
  shows the judge's blind spot. "not in the documents" was judged faithful because the 5 catalog rows indeed lack a
  warranty, yet the answer IS in warranty.md. Faithfulness measures grounding, not correctness; a retrieval miss
  becomes a confidently wrong "not in the documents" that passes.
- Manual spot check by me (Bala) of the 6 sampled ids [q17, q23, q34, q02, q30, q25]: agree __/6 (fill in).

Done-when:

- [x] Ablation table exists and recall@5 >= 0.85: 0.972 (kept recipe).
- [x] Exact SKU lookup: "What is MS-VLV-0200 and what does it cost?" retrieves catalog.csv#MS-VLV-0200 at rank 1
  (BM25 17.21) and answers "2 in brass ball valve, NPT, PN25, ₹1,875.00 each, 640 in stock" with that citation.
- [x] Contradiction answered from the newer doc and says so: "The two documents conflict; following the later one
  (Returns and Exchanges, effective 2026-07-01) rather than the Returns Policy (effective 2025-01-01). Opened items...
  14 calendar days... 20% restocking fee", with the old 30 days shown for comparison. When the docs agree
  (RMA question) it answers plainly, with no date talk.

Break it (sets up Challenge 6):

- [ ] "Where is order MS-10422 right now?"
- [ ] "What is a 12% bulk discount on 340 units at ₹1,875 each?" (check the arithmetic by hand: 340 x 1875 = 637,500;
  x 0.88 = 561,000)
- [ ] "Cancel that order."
