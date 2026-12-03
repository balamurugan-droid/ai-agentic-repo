#!/usr/bin/env python3
"""Challenge 4 Break it: "how good is your retrieval, as a number?"

A quick, honest probe (not the Challenge 5 golden set): 14 questions, each mapped to the policy file(s) whose
text answers it. Reports hit@1 and hit@4 at FILE level (a hit = any retrieved chunk comes from an expected
file) plus the rank of the first correct file. Embedding calls only, no LLM calls.
Usage: .venv/bin/python scripts/ch04_retrieval_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from desk.rag.store import PolicyIndex  # noqa: E402

PROBES: list[tuple[str, set[str]]] = [
    ("What is the return window for opened items?", {"returns.md", "returns-and-exchanges-2026.md"}),
    ("Can a customer return opened safety gloves?", {"returns-and-exchanges-2026.md"}),
    ("How long is the warranty on a brass valve?", {"warranty.md"}),
    ("What is the warranty on pressure gauges?", {"warranty.md"}),
    ("What discount applies to 340 units of one SKU?", {"bulk-pricing.md"}),
    ("Can quantities of different SKUs be combined to reach a discount tier?", {"bulk-pricing.md"}),
    ("Can PVC solvent cement be shipped by air?", {"hazardous-goods.md"}),
    ("What is the delivery estimate to Guwahati by surface?", {"shipping-and-delivery.md"}),
    ("What is the same-day dispatch cut-off time?", {"shipping-and-delivery.md"}),
    ("Who must approve a refund of 7,500 rupees?", {"refunds-and-approvals.md"}),
    ("What credit terms does a gold tier customer get?", {"credit-terms.md"}),
    ("Can an order be cancelled after it has shipped?", {"order-changes-and-cancellations.md"}),
    ("What compensation does a customer get if an order is 7 days late?", {"backorders-and-delays.md"}),
    ("How soon must damaged goods be reported?", {"damaged-and-incorrect-goods.md"}),
]


def main() -> int:
    library = PolicyIndex()
    first_hits = top4_hits = 0
    print(f"{'rank':>5}  question  ->  top-4 retrieved")
    for question, expected in PROBES:
        hits = library.search(question, k=4)
        sources = [h.chunk.source for h in hits]
        rank = next((n for n, src in enumerate(sources, 1) if src in expected), None)
        first_hits += rank == 1
        top4_hits += rank is not None
        listing = ", ".join(f"{h.chunk.chunk_id}({h.score:.2f})" for h in hits)
        print(f"{rank if rank else 'MISS':>5}  {question}\n         -> {listing}")
    total = len(PROBES)
    print(f"\nfile-level hit@1 = {first_hits}/{total} ({first_hits / total:.0%}) | "
          f"hit@4 = {top4_hits}/{total} ({top4_hits / total:.0%})")
    print("Caveat: a file-level hit can still be the wrong chunk of that file (e.g. half a table).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
