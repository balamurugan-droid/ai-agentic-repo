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
