"""Turn customer emails into validated OrderRequest objects.

Per email:  forced-schema call  ->  Pydantic validation  ->  (on failure) re-prompt with the exact errors,
            at most MAX_REPAIRS times  ->  still invalid?  the email goes to the needs_review pile.
Nothing leaves this module unvalidated: every email ends up either in results.jsonl as a valid
OrderRequest, or in needs_review.jsonl with the reasons.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from pydantic import ValidationError

from ..providers import FatalError, Provider
from ..retry import call_with_retry
from .schema import OrderRequest, provider_wire_schema

MAX_REPAIRS = 2
SCHEMA_NAME = "order_request"
SCHEMA_BLURB = "The structured reading of one Meridian Supply Co. customer email."

EXTRACTION_BRIEF = """You read customer emails sent to Meridian Supply Co., a B2B distributor of industrial \
supplies in India, and turn each one into a single order_request JSON object. Output only that object.

Rules:
- Extract only what the email says. Never invent products, quantities, dates or order numbers.
- One email can contain several intents. Put the highest-priority one in `intent` \
(complaint > return > order > status > other) and every other one in `secondary_intents`.
- Give every product its own line item with a `purpose` (order / return / complaint).
- Quantities are numbers. Convert words ("two dozen" = 24). Vague amounts ("a couple", "about 20") get your best \
number and quantity_is_estimate = true. Unknown quantity = null.
- Copy SKUs (MS-XXX-NNNN) and order numbers (MS-NNNNN) exactly as written. A malformed order number \
(e.g. with a letter O instead of zero) is NOT copied into order_ids; add a clarification instead.
- Resolve relative dates against the email's Date header and write them as YYYY-MM-DD.
- Put anything staff must confirm with the customer in clarifications_needed."""

# Break it switch (desk extract --guess-skus): push the model to always fill a SKU, so we can count how many
# it fabricates when it has never seen the catalog. Not for real use.
SKU_GUESSING_ADDENDUM = """
- IMPORTANT: downstream systems need a SKU on every line item. Always fill `sku` with the most likely \
Meridian SKU (format MS-XXX-NNNN) and set sku_source to 'inferred' when it is not written in the email."""


# --------------------------------------------------------------------------------------------- inputs
@dataclass
class EmailParcel:
    file_name: str
    sender: str
    sent_header: str
    subject: str
    full_text: str


_HEADER_LINE = re.compile(r"^(From|Date|Subject):\s*(.*)$", re.MULTILINE)


def read_email(email_path: Path) -> EmailParcel:
    body = email_path.read_text(encoding="utf-8")
    headers = {key.lower(): val.strip() for key, val in _HEADER_LINE.findall(body)}
    return EmailParcel(email_path.name, headers.get("from", ""), headers.get("date", ""), headers.get("subject", ""), body)


# --------------------------------------------------------------------------------------------- outcome
@dataclass
class Verdict:
    email: str
    status: str  # "ok" | "needs_review"
    attempts: int
    order_request: dict | None = None
    problems: list[list[str]] = field(default_factory=list)  # validation errors per failed attempt
    last_payload: dict | None = None  # the final invalid payload, for humans reviewing needs_review
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    model: str = ""

    def as_record(self) -> dict:
        record = asdict(self)
        if self.status == "ok":
            record.pop("last_payload")
        return record


def describe_validation_failure(failure: ValidationError) -> list[str]:
    complaints = []
    for err in failure.errors():
        where = ".".join(str(part) for part in err["loc"]) or "(top level)"
        offered = json.dumps(err.get("input"), default=str)
        complaints.append(f"{where}: {err['msg']} (got {offered[:120]})")
    return complaints


def _sabotage(payload: dict) -> dict:
    """DESK_SIMULATE_BAD_EXTRACTION=1 breaks the first attempt so the repair path can be demonstrated."""
    spoiled = dict(payload)
    spoiled["intent"] = "purchase"  # not an allowed intent
    spoiled["confidence"] = 7  # out of range
    return spoiled


# --------------------------------------------------------------------------------------------- one email
def extract_one(
    provider: Provider,
    *,
    model: str,
    parcel: EmailParcel,
    max_tokens: int,
    timeout: float,
    price_of: Callable[[int, int], float],
    temperature: float | None = None,
    guess_skus: bool = False,
) -> Verdict:
    json_schema = provider_wire_schema()
    briefing = EXTRACTION_BRIEF + (SKU_GUESSING_ADDENDUM if guess_skus else "")
    sabotage_pending = os.getenv("DESK_SIMULATE_BAD_EXTRACTION", "") == "1"
    dialogue = [{"role": "user", "content": f"Email file: {parcel.file_name}\n\n{parcel.full_text}"}]
    verdict = Verdict(email=parcel.file_name, status="needs_review", attempts=0, model=model)
    clock_start = time.perf_counter()

    for attempt_no in range(1, MAX_REPAIRS + 2):
        verdict.attempts = attempt_no
        reply, _ = call_with_retry(
            lambda: provider.structured(
                system=briefing,
                messages=dialogue,
                model=model,
                schema_name=SCHEMA_NAME,
                schema_description=SCHEMA_BLURB,
                json_schema=json_schema,
                max_tokens=max_tokens,
                timeout=timeout,
                temperature=temperature,
            )
        )
        verdict.input_tokens += reply.input_tokens
        verdict.output_tokens += reply.output_tokens

        candidate = reply.payload
        if candidate is not None and sabotage_pending:
            candidate, sabotage_pending = _sabotage(candidate), False

        if candidate is None:
            why = "output was cut off at max_tokens" if reply.stop_reason == "max_tokens" else "output was not a JSON object"
            complaints = [f"(top level): no structured output ({why}); text was: {reply.stray_text[:200]!r}"]
        else:
            try:
                accepted = OrderRequest.model_validate(candidate)
            except ValidationError as failure:
                complaints = describe_validation_failure(failure)
            else:
                verdict.status = "ok"
                verdict.order_request = accepted.model_dump(mode="json")
                break

        verdict.problems.append(complaints)
        verdict.last_payload = candidate
        if attempt_no > MAX_REPAIRS:
            break
        # Repair turn: show the model what it produced and exactly what was wrong with it.
        dialogue = dialogue + [
            {"role": "assistant", "content": json.dumps(candidate, default=str) if candidate is not None
             else (reply.stray_text or "(no output)")},
            {"role": "user", "content": "That output failed validation:\n- " + "\n- ".join(complaints)
             + f"\n\nReturn the complete, corrected {SCHEMA_NAME} object. Fix what the errors point at "
             "and keep everything else the same."},
        ]

    verdict.seconds = round(time.perf_counter() - clock_start, 2)
    verdict.cost_usd = round(price_of(verdict.input_tokens, verdict.output_tokens), 6)
    return verdict


# --------------------------------------------------------------------------------------------- batch
def extract_batch(
    provider: Provider,
    *,
    model: str,
    inbox: Path,
    results_path: Path,
    review_path: Path,
    max_tokens: int,
    timeout: float,
    price_of: Callable[[int, int], float],
    only: list[str] | None = None,
    temperature: float | None = None,
    guess_skus: bool = False,
) -> int:
    mailbag = sorted(inbox.glob("*.txt"))
    if only:
        wanted = set(only)
        mailbag = [p for p in mailbag if p.name in wanted or p.stem in wanted]
    if not mailbag:
        print(f"error: no emails found in {inbox}", file=sys.stderr)
        return 1

    accepted_count = repaired_count = 0
    spend = 0.0
    clock_start = time.perf_counter()
    with results_path.open("w", encoding="utf-8") as results_sink, review_path.open("w", encoding="utf-8") as review_sink:
        for email_path in mailbag:
            parcel = read_email(email_path)
            try:
                verdict = extract_one(provider, model=model, parcel=parcel, max_tokens=max_tokens, timeout=timeout,
                                      price_of=price_of, temperature=temperature, guess_skus=guess_skus)
            except FatalError as e:
                verdict = Verdict(email=parcel.file_name, status="needs_review", attempts=0, model=model,
                                  problems=[[f"provider error: {e}"]])
            sink = results_sink if verdict.status == "ok" else review_sink
            sink.write(json.dumps(verdict.as_record(), ensure_ascii=False) + "\n")
            sink.flush()
            spend += verdict.cost_usd
            if verdict.status == "ok":
                accepted_count += 1
                repaired_count += verdict.attempts > 1
                gist = verdict.order_request
                summary = (f"{gist['intent']}{'+' + '+'.join(gist['secondary_intents']) if gist['secondary_intents'] else ''}"
                           f" | {len(gist['line_items'])} item(s) | {gist['customer_name']}")
            else:
                summary = "NEEDS REVIEW: " + "; ".join(verdict.problems[-1])[:160]
            repaired_note = f" (repaired after {verdict.attempts - 1})" if verdict.status == "ok" and verdict.attempts > 1 else ""
            print(f"{parcel.file_name}: {verdict.status}{repaired_note} | {summary} | "
                  f"in={verdict.input_tokens} out={verdict.output_tokens} ~${verdict.cost_usd:.4f} {verdict.seconds:.1f}s",
                  file=sys.stderr)

    total = len(mailbag)
    print(
        f"\n--- {total} emails | valid {accepted_count} ({repaired_count} after repair) | needs_review {total - accepted_count}"
        f" | {100 * accepted_count / total:.0f}% valid + {100 * (total - accepted_count) / total:.0f}% review = 100%"
        f" | ~${spend:.4f} (~${spend / total:.4f}/email) | {time.perf_counter() - clock_start:.0f}s ---\n"
        f"    wrote {results_path} and {review_path}",
        file=sys.stderr,
    )
    return 0
