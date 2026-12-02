# Desk (Agentic AI Engineering challenges)

Customer-operations assistant for the fictional Meridian Supply Co. Built progressively, one tagged challenge at a time.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env   # then edit; .env is gitignored
```

## Challenge 1
```bash
desk ask "Explain AWS IAM in three simple sentences."
desk ask --provider azure "What is the capital of France?"
DESK_SIMULATE_FAILURE=429 desk ask "hi"   # retries 3x, then fails clearly
```
Primary provider: Bedrock (Converse API). Secondary: Azure Responses API.
