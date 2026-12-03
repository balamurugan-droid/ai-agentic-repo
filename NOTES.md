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
