"""Field-level accuracy of results.jsonl against hand labels, and a SKU audit against catalog.csv."""
from __future__ import annotations

import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path


def _load_jsonl(jsonl_path: Path) -> list[dict]:
    if not jsonl_path.exists():
        return []
    return [json.loads(row) for row in jsonl_path.read_text(encoding="utf-8").splitlines() if row.strip()]


def _squash_name(company: str | None) -> str:
    if not company:
        return ""
    return re.sub(r"[^a-z0-9]", "", company.lower().replace("&", "and"))


@dataclass
class Tally:
    hits: int = 0
    tries: int = 0
    slips: list[str] = field(default_factory=list)

    def mark(self, success: bool, email: str, detail: str = "") -> None:
        self.tries += 1
        self.hits += success
        if not success:
            self.slips.append(f"{email}: {detail}")

    @property
    def ratio(self) -> float | None:
        return self.hits / self.tries if self.tries else None


def _pair_items(gold_items: list[dict], guessed_items: list[dict]) -> list[tuple[dict, dict | None]]:
    """Greedy match: a guessed item matches a gold item by exact SKU, or by all gold keywords in its description."""
    unclaimed = list(guessed_items)
    pairing = []
    for gold_item in gold_items:
        partner = None
        for candidate in unclaimed:
            same_sku = gold_item.get("sku") and candidate.get("sku") == gold_item["sku"]
            wording = (candidate.get("description") or "").lower()
            same_words = all(word in wording for word in gold_item["keywords"])
            if same_sku or same_words:
                partner = candidate
                break
        if partner is not None:
            unclaimed.remove(partner)
        pairing.append((gold_item, partner))
    return pairing


def evaluate_extraction(gold_path: Path, results_path: Path, review_path: Path, verbose: bool) -> int:
    gold_ledger = _load_jsonl(gold_path)
    if not gold_ledger:
        print(f"error: no labels in {gold_path}", file=sys.stderr)
        return 1
    produced = {row["email"]: row["order_request"] for row in _load_jsonl(results_path)}
    parked = {row["email"] for row in _load_jsonl(review_path)}

    scorecard = {name: Tally() for name in (
        "intent", "secondary_intents", "customer_name", "order_ids", "requested_date", "urgency",
        "items_recall", "items_precision", "item_purpose", "item_sku", "item_quantity")}
    unlabelled_output = 0

    for gold in gold_ledger:
        email = gold["email"]
        guess = produced.get(email)
        if guess is None:
            # An email in needs_review (or missing) scores zero on every field: it produced nothing usable.
            reason = "in needs_review" if email in parked else "missing from results"
            for name in ("intent", "secondary_intents", "customer_name", "order_ids", "requested_date", "urgency"):
                scorecard[name].mark(False, email, reason)
            for _ in gold["line_items"]:
                scorecard["items_recall"].mark(False, email, reason)
            continue

        scorecard["intent"].mark(guess["intent"] == gold["intent"], email, f"{guess['intent']} != {gold['intent']}")
        scorecard["secondary_intents"].mark(
            set(guess["secondary_intents"]) == set(gold["secondary_intents"]), email,
            f"{sorted(guess['secondary_intents'])} != {sorted(gold['secondary_intents'])}")
        scorecard["customer_name"].mark(
            _squash_name(guess["customer_name"]) == _squash_name(gold["customer_name"]), email,
            f"{guess['customer_name']!r} != {gold['customer_name']!r}")
        scorecard["order_ids"].mark(set(guess["order_ids"]) == set(gold["order_ids"]), email,
                                    f"{sorted(guess['order_ids'])} != {sorted(gold['order_ids'])}")
        scorecard["requested_date"].mark(guess["requested_date"] == gold["requested_date"], email,
                                         f"{guess['requested_date']} != {gold['requested_date']}")
        scorecard["urgency"].mark(guess["urgency"] == gold["urgency"], email, f"{guess['urgency']} != {gold['urgency']}")

        pairing = _pair_items(gold["line_items"], guess["line_items"])
        claimed = [partner for _, partner in pairing if partner is not None]
        for gold_item, partner in pairing:
            label = gold_item.get("sku") or "+".join(gold_item["keywords"])
            scorecard["items_recall"].mark(partner is not None, email, f"missed {label}")
            if partner is None:
                continue
            scorecard["item_purpose"].mark(partner["purpose"] == gold_item["purpose"], email,
                                           f"{label}: purpose {partner['purpose']} != {gold_item['purpose']}")
            if gold_item.get("sku"):
                scorecard["item_sku"].mark(partner.get("sku") == gold_item["sku"], email,
                                           f"{label}: sku {partner.get('sku')} != {gold_item['sku']}")
            if gold_item.get("quantity") is not None:
                scorecard["item_quantity"].mark(partner.get("quantity") == gold_item["quantity"], email,
                                                f"{label}: qty {partner.get('quantity')} != {gold_item['quantity']}")
        for spare in guess["line_items"]:
            if not any(spare is c for c in claimed):
                scorecard["items_precision"].mark(False, email, f"extra item {spare.get('sku') or spare['description']!r}")
        for _ in claimed:
            scorecard["items_precision"].mark(True, email)

    labelled = {g["email"] for g in gold_ledger}
    unlabelled_output = len(set(produced) - labelled)

    print(f"Field-level accuracy on {len(gold_ledger)} hand-labelled emails ({gold_path})\n")
    print(f"{'field':<20}{'correct':>10}{'accuracy':>10}")
    print("-" * 40)
    ratios = []
    for name, tally in scorecard.items():
        shown = "n/a" if tally.ratio is None else f"{tally.ratio:.0%}"
        if tally.ratio is not None:
            ratios.append(tally.ratio)
        print(f"{name:<20}{f'{tally.hits}/{tally.tries}':>10}{shown:>10}")
    print("-" * 40)
    print(f"{'macro average':<20}{'':>10}{sum(ratios) / len(ratios):>10.0%}")
    in_review = sum(1 for g in gold_ledger if g["email"] in parked)
    print(f"\nlabelled emails in needs_review: {in_review}; unlabelled emails with output: {unlabelled_output}")
    if verbose:
        print("\nMisses:")
        for name, tally in scorecard.items():
            for slip in tally.slips:
                print(f"  [{name}] {slip}")
    else:
        print("(run with --verbose to list every miss)")
    return 0


def audit_skus(results_path: Path, catalog_path: Path) -> int:
    """Break it: which SKUs did the model fill in, and do they exist in the catalog?"""
    with catalog_path.open(encoding="utf-8") as catalog_file:
        catalog = {row["sku"]: row for row in csv.DictReader(catalog_file)}
    counts = {"stated": [0, 0], "inferred": [0, 0]}  # [total, not in catalog]
    no_sku = 0
    print(f"{'email':<14}{'source':<10}{'sku':<14}{'in catalog?':<13}customer wording  ->  catalog name")
    print("-" * 110)
    for row in _load_jsonl(results_path):
        for item in row["order_request"]["line_items"]:
            sku = item.get("sku")
            if not sku:
                no_sku += 1
                continue
            origin = item.get("sku_source") or "?"
            known = catalog.get(sku)
            counts.setdefault(origin, [0, 0])
            counts[origin][0] += 1
            counts[origin][1] += known is None
            if known:
                verdict_text = "yes"
            else:
                verdict_text = "NO-customer" if origin == "stated" else "NO-INVENTED"
            print(f"{row['email']:<14}{origin:<10}{sku:<14}{verdict_text:<13}"
                  f"{item['description'][:40]!r}  ->  {known['name'] if known else '-'}")
    print("-" * 110)
    for origin, (total, invented) in counts.items():
        if total:
            blame = "(customer typed a SKU that doesn't exist)" if origin == "stated" else "(model fabricated them)"
            print(f"{origin:>9} SKUs: {total}, not in catalog: {invented} {blame if invented else ''}")
    print(f"line items with no SKU (left blank): {no_sku}")
    print("Note: a SKU that exists can still be the WRONG product. Compare the wording with the catalog name above.")
    return 0
