"""Tax lots and how a sale relieves them (FIFO, average cost, lowest gain first).

* ``fifo``: oldest units first, each at its own cost.
* ``average``: every unit costs the average of all units held (POL.1032/2015 names the average
  acquisition price for successive purchases). Units still leave oldest lot first;
  every remaining lot is then re-costed at the average, so total cost is conserved.
* ``min_gain``: highest EUR cost per unit first, which realises the lowest gain or a loss. Used to
  study tax-aware selling (methodology §4.5); whether Greece allows it is not confirmed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

UNIT_EPS = 1e-9


class LotMethod(StrEnum):
    FIFO = "fifo"
    AVERAGE = "average"
    MIN_GAIN = "min_gain"


@dataclass
class Lot:
    lot_id: str
    instrument: str
    open_date: date
    units: float
    cost_ccy: float  # total cost incl. buy costs, in the instrument's currency
    cost_eur: float


@dataclass(frozen=True)
class Relief:
    """Units taken from one lot, with the cost they carry away."""

    lot_id: str
    open_date: date
    units: float
    cost_ccy: float
    cost_eur: float


def relieve(lots: list[Lot], qty: float, method: LotMethod = LotMethod.FIFO) -> list[Relief]:
    """Take ``qty`` units out of ``lots`` (one instrument, oldest first), changing them in place.
    Lots that reach zero units stay in the list; the caller drops them."""
    held = sum(lot.units for lot in lots)
    if qty > held + UNIT_EPS:
        raise ValueError(f"selling {qty} units, only {held} held")
    if method is LotMethod.AVERAGE and held > UNIT_EPS:
        eur = sum(lot.cost_eur for lot in lots) / held
        ccy = sum(lot.cost_ccy for lot in lots) / held
        for lot in lots:
            lot.cost_eur, lot.cost_ccy = lot.units * eur, lot.units * ccy
    order = [lot for lot in lots if lot.units > UNIT_EPS]
    if method is LotMethod.MIN_GAIN:
        order.sort(key=lambda lot: -lot.cost_eur / lot.units)  # stable: oldest first on ties
    out: list[Relief] = []
    remaining = qty
    for lot in order:
        if remaining <= UNIT_EPS:
            break
        take = min(lot.units, remaining)
        share = take / lot.units
        cost_eur, cost_ccy = lot.cost_eur * share, lot.cost_ccy * share
        out.append(Relief(lot.lot_id, lot.open_date, take, cost_ccy, cost_eur))
        lot.units -= take
        lot.cost_eur -= cost_eur
        lot.cost_ccy -= cost_ccy
        remaining -= take
    return out
