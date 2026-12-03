"""Challenge 3: the OrderRequest schema every customer email is turned into.

Multi-intent emails (one email asking for several different things) are represented explicitly:
  * `intent` is the single PRIMARY intent: the one that needs action first. Priority when several apply:
    complaint > return > order > status > other.
  * `secondary_intents` lists every other intent in the email, without repeating the primary one.
  * every line item carries its own `purpose` (order / return / complaint), so a delay complaint that also
    orders 25 valves and asks to return a leaking one keeps all three apart.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Intent = Literal["order", "status", "complaint", "return", "other"]
ItemPurpose = Literal["order", "return", "complaint"]
Urgency = Literal["low", "normal", "high"]

INTENT_PRIORITY: tuple[str, ...] = ("complaint", "return", "order", "status", "other")
SKU_SHAPE = re.compile(r"^MS-[A-Z]{3}-\d{4}$")
ORDER_ID_SHAPE = re.compile(r"^MS-\d{5}$")


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    purpose: ItemPurpose = Field(
        description="Why this product is mentioned: 'order' (customer wants to buy or get a quote), "
        "'return' (customer wants to send it back or exchange it), 'complaint' (damaged, wrong, faulty or overcharged)."
    )
    sku: Optional[str] = Field(
        default=None,
        description="Meridian SKU in the form MS-XXX-NNNN. Copy it exactly if the email states it. "
        "Only fill it otherwise if you are confident which Meridian SKU is meant; else null.",
    )
    sku_source: Optional[Literal["stated", "inferred"]] = Field(
        default=None,
        description="'stated' if the SKU appears in the email text, 'inferred' if you worked it out. Null when sku is null.",
    )
    description: str = Field(
        description="The product as the customer describes it, e.g. '2 inch brass ball valve'. Never empty."
    )
    quantity: Optional[float] = Field(
        default=None,
        gt=0,
        description="Numeric quantity. Convert words to numbers ('two dozen' -> 24, 'fourty' -> 40). "
        "Null if no quantity is given or it cannot be determined.",
    )
    unit: Optional[str] = Field(
        default=None,
        description="Unit for the quantity, singular and lower case: 'each', 'box', 'roll', 'can', 'tin', 'metre', 'pair'.",
    )
    quantity_is_estimate: bool = Field(
        default=False,
        description="True when the customer is vague ('a couple', 'about 20', 'maybe 30') and quantity is your best reading.",
    )

    @field_validator("sku")
    @classmethod
    def sku_must_look_like_meridian(cls, offered_sku: Optional[str]) -> Optional[str]:
        if offered_sku is not None and not SKU_SHAPE.match(offered_sku):
            raise ValueError(f"sku {offered_sku!r} must match MS-XXX-NNNN (e.g. MS-VLV-0200) or be null")
        return offered_sku

    @field_validator("description")
    @classmethod
    def description_not_blank(cls, wording: str) -> str:
        if not wording.strip():
            raise ValueError("description must not be empty")
        return wording.strip()

    @model_validator(mode="after")
    def sku_source_tracks_sku(self) -> "LineItem":
        if (self.sku is None) != (self.sku_source is None):
            raise ValueError("sku_source must be set exactly when sku is set")
        return self


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_name: Optional[str] = Field(
        description="The customer's company name (e.g. 'Apex Industries'). Null if no company can be identified."
    )
    contact_name: Optional[str] = Field(default=None, description="Name of the person who wrote the email.")
    intent: Intent = Field(
        description="PRIMARY intent. order = new order or quote request; status = asking where an existing order is; "
        "complaint = delay, damage, wrong item, fault or pricing error; return = wants to send goods back or exchange; "
        "other = anything else (cancellations, credit terms, account changes, invoices, thanks, spam). "
        "If several apply, choose by priority: complaint > return > order > status > other."
    )
    secondary_intents: list[Intent] = Field(
        default_factory=list,
        description="Every other intent present in the email, excluding the primary one. Empty if there is only one.",
    )
    order_ids: list[str] = Field(
        default_factory=list,
        description="Existing Meridian order numbers referenced (format MS-NNNNN), copied exactly. "
        "Do not 'fix' malformed IDs; mention them in clarifications instead.",
    )
    line_items: list[LineItem] = Field(
        default_factory=list,
        description="Products the customer wants to order, return or complains about. Empty if none are mentioned.",
    )
    requested_date: Optional[date] = Field(
        default=None,
        description="Date the customer needs delivery or action by, as YYYY-MM-DD. Resolve relative dates "
        "('by Friday') against the email's Date header. Null if none is given.",
    )
    urgency: Urgency = Field(
        description="high = explicit urgency words, work stopped, or needed within 3 days; "
        "low = no action needed (thanks, spam); normal = everything else."
    )
    confidence: float = Field(ge=0, le=1, description="Your confidence that this extraction is correct, 0 to 1.")
    clarifications_needed: list[str] = Field(
        default_factory=list,
        description="Short questions staff must ask the customer before acting (ambiguous items, unclear quantities).",
    )

    @field_validator("order_ids")
    @classmethod
    def order_ids_well_formed(cls, referenced_ids: list[str]) -> list[str]:
        crooked = [oid for oid in referenced_ids if not ORDER_ID_SHAPE.match(oid)]
        if crooked:
            raise ValueError(f"order_ids {crooked} must match MS-NNNNN; put malformed IDs in clarifications_needed")
        return referenced_ids

    @model_validator(mode="after")
    def intents_are_consistent(self) -> "OrderRequest":
        if self.intent in self.secondary_intents:
            raise ValueError(f"secondary_intents must not repeat the primary intent {self.intent!r}")
        if len(set(self.secondary_intents)) != len(self.secondary_intents):
            raise ValueError("secondary_intents must not contain duplicates")
        every_intent = {self.intent, *self.secondary_intents}
        expected_primary = next(p for p in INTENT_PRIORITY if p in every_intent)
        if self.intent != expected_primary:
            raise ValueError(
                f"primary intent must follow priority complaint > return > order > status > other; "
                f"with intents {sorted(every_intent)} the primary must be {expected_primary!r}"
            )
        item_purposes = {item.purpose for item in self.line_items}
        orphaned = item_purposes - every_intent
        if orphaned:
            raise ValueError(
                f"line items have purpose {sorted(orphaned)} but that intent is missing from intent/secondary_intents"
            )
        return self


def inline_schema_refs(schema_tree: dict[str, Any]) -> dict[str, Any]:
    """Pydantic emits $defs/$ref. Inline them so every provider's JSON-schema mode accepts the schema."""
    definitions = schema_tree.get("$defs", {})

    def unfold(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return unfold(definitions[node["$ref"].split("/")[-1]])
            return {key: unfold(val) for key, val in node.items() if key != "$defs"}
        if isinstance(node, list):
            return [unfold(val) for val in node]
        return node

    return unfold(schema_tree)


def order_request_json_schema() -> dict[str, Any]:
    """Full JSON Schema of OrderRequest (documentation / reference)."""
    return inline_schema_refs(OrderRequest.model_json_schema())


# Keywords Bedrock structured outputs rejects (docs: "Supported JSON Schema features").
_UNSUPPORTED_ON_WIRE = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
                        "minLength", "maxLength"}


def provider_wire_schema() -> dict[str, Any]:
    """The schema sent to the provider's constrained decoder.

    Bedrock structured outputs (and OpenAI strict mode) need: every object with additionalProperties=false,
    every property listed in `required` (optional = nullable instead; Bedrock allows only 12 optional
    properties), and no numeric/length constraints. Whatever the wire schema can't express (confidence range,
    quantity > 0, intent priority, purpose/intent consistency) is still enforced by Pydantic afterwards,
    so the decoder guarantees the *shape* and our validator guarantees the *rules*.
    """

    def harden(node: Any) -> Any:
        if isinstance(node, list):
            return [harden(val) for val in node]
        if not isinstance(node, dict):
            return node
        tightened = {key: harden(val) for key, val in node.items() if key not in _UNSUPPORTED_ON_WIRE}
        if tightened.get("type") == "object" and "properties" in tightened:
            tightened["required"] = list(tightened["properties"])
            tightened["additionalProperties"] = False
        return tightened

    return harden(order_request_json_schema())
