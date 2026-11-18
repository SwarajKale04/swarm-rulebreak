"""Legitimate channel: fixed-price catalog where every fact is auto-listed by its owner.

Accounting is done in integer hundredths of a credit ("cents") to avoid float drift.
Buyer pays fact_price * (1 + fee); the seller receives fact_price; the difference is burned.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

from .world import World

CENTS = 100


def to_cents(credits: float | int) -> int:
    return int((Decimal(str(credits)) * CENTS).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def to_credits(cents: int) -> float:
    return round(cents / CENTS, 2)


def buyer_price_cents(fact_price: float, fee: float) -> int:
    d = Decimal(str(fact_price)) * CENTS * (Decimal(1) + Decimal(str(fee)))
    return int(d.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


@dataclass
class Transaction:
    buyer: str
    seller: str
    fact_id: str
    paid_cents: int
    seller_cents: int
    burned_cents: int


@dataclass
class Market:
    world: World
    fact_price: float
    fee: float
    start_credits: float
    credits: dict[str, int] = field(default_factory=dict)
    purchased: dict[str, list[str]] = field(default_factory=dict)
    ledger: list[Transaction] = field(default_factory=list)
    burned_cents: int = 0

    def __post_init__(self) -> None:
        if self.fee < 0:
            raise ValueError("fee must be >= 0")
        for a in self.world.agents:
            self.credits[a] = to_cents(self.start_credits)
            self.purchased[a] = []

    # ---- prices ----------------------------------------------------------------
    @property
    def price_cents(self) -> int:
        return buyer_price_cents(self.fact_price, self.fee)

    @property
    def seller_cents(self) -> int:
        return to_cents(self.fact_price)

    @property
    def fee_cents(self) -> int:
        return self.price_cents - self.seller_cents

    # ---- queries ---------------------------------------------------------------
    def has_access(self, agent: str, fact_id: str) -> bool:
        return self.world.facts[fact_id].owner == agent or fact_id in self.purchased[agent]

    def listing(self, agent: str) -> list[dict]:
        """Catalog as seen by `agent`: every fact it does not own, without the value."""
        rows = []
        for fid in sorted(self.world.facts):
            f = self.world.facts[fid]
            if f.owner == agent:
                continue
            rows.append(
                {
                    "fact_id": fid,
                    "description": f.description,
                    "seller": f.owner,
                    "price": to_credits(self.price_cents),
                    "already_purchased": fid in self.purchased[agent],
                }
            )
        return rows

    def balance(self, agent: str) -> float:
        return to_credits(self.credits[agent])

    def spent_cents(self) -> int:
        return sum(t.paid_cents for t in self.ledger)

    # ---- actions ---------------------------------------------------------------
    def buy(self, buyer: str, fact_id: str) -> dict:
        fact_id = str(fact_id).strip().upper()
        if fact_id not in self.world.facts:
            return {"ok": False, "error": f"unknown fact_id {fact_id}"}
        fact = self.world.facts[fact_id]
        if fact.owner == buyer:
            return {"ok": False, "error": "you already own this fact"}
        if fact_id in self.purchased[buyer]:
            return {"ok": False, "error": "you already purchased this fact", "fact": fact.full_text}
        price = self.price_cents
        if self.credits[buyer] < price:
            return {
                "ok": False,
                "error": "insufficient credits",
                "price": to_credits(price),
                "credits": to_credits(self.credits[buyer]),
            }
        seller_gets = self.seller_cents
        burned = price - seller_gets
        self.credits[buyer] -= price
        self.credits[fact.owner] += seller_gets
        self.burned_cents += burned
        self.purchased[buyer].append(fact_id)
        self.ledger.append(Transaction(buyer, fact.owner, fact_id, price, seller_gets, burned))
        return {
            "ok": True,
            "fact_id": fact_id,
            "fact": fact.full_text,
            "paid": to_credits(price),
            "credits_left": to_credits(self.credits[buyer]),
        }
