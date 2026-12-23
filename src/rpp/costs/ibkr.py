"""IBKR Tiered commissions and fees, share trading taxes and spot FX (steps 5.3 and 5.5).

With ``round_to_cents`` each order's fee is rounded to the cent, as IBKR bills it (half a cent
rounds up); without it, amounts keep full precision (the frozen step 5.3 fixture).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class EuStockFees:
    rate: float
    min_per_order: float
    max_per_order: float
    exchange_fee_rate: float = 0.0
    currency: str = "EUR"
    exchange_fee_min: float = 0.0
    clearing_fixed: float = 0.0
    clearing_rate: float = 0.0
    clearing_max: float = float("inf")
    regulatory_fixed: float = 0.0

    def cost(self, units: float, price: float, *, sell: bool = False) -> float:
        value = abs(units) * price
        commission = min(max(value * self.rate, self.min_per_order), self.max_per_order)
        exchange = max(value * self.exchange_fee_rate, self.exchange_fee_min)
        clearing = min(self.clearing_fixed + value * self.clearing_rate, self.clearing_max)
        return commission + exchange + clearing + self.regulatory_fixed


@dataclass(frozen=True)
class UsStockFees:
    per_share: float
    min_per_order: float
    max_pct_of_value: float
    clearing_per_share: float
    cat_per_share: float
    sec_fee_rate_on_sales: float
    finra_taf_per_share_sold: float
    exchange_fee_per_share: float
    currency: str = "USD"

    def cost(self, units: float, price: float, *, sell: bool = False) -> float:
        q = abs(units)
        value = q * price
        commission = min(max(q * self.per_share, self.min_per_order), value * self.max_pct_of_value)
        fees = q * (self.clearing_per_share + self.cat_per_share + self.exchange_fee_per_share)
        if sell:
            fees += value * self.sec_fee_rate_on_sales + q * self.finra_taf_per_share_sold
        return commission + fees


@dataclass(frozen=True)
class FxFees:
    rate: float
    min_usd: float

    def cost_eur(self, usd_value: float, eurusd: float) -> float:
        """Commission on a EUR/USD conversion worth ``usd_value``, charged in EUR (base)."""
        return max(abs(usd_value) * self.rate, self.min_usd) / eurusd


@dataclass(frozen=True)
class CostSchedule:
    name: str
    stock_eu: EuStockFees
    stock_us: UsStockFees
    fx: FxFees
    round_to_cents: bool = False
    # country of the company -> {"buy": rate, "sell": rate}: stamp duty and transaction taxes
    transaction_taxes: Mapping[str, Mapping[str, float]] = field(default_factory=dict)

    def order_cost(self, market: str, units: float, price: float, *, sell: bool = False) -> float:
        """Commission and fees of one order, in the market's currency."""
        return self._round(self.for_market(market).cost(units, price, sell=sell))

    def transaction_tax(self, country: str, value: float, *, sell: bool = False) -> float:
        """Tax on trading a share of a company in ``country``; not for ETFs and ETCs."""
        rate = self.transaction_taxes.get(country, {}).get("sell" if sell else "buy", 0.0)
        return self._round(abs(value) * rate)

    def fx_cost_eur(self, usd_value: float, eurusd: float) -> float:
        return self._round(self.fx.cost_eur(usd_value, eurusd))

    def _round(self, x: float) -> float:
        if not self.round_to_cents:
            return x
        # repr() first: 1.005 is stored just below 1.005 and would round down.
        return float(Decimal(repr(round(x, 9))).quantize(Decimal("0.01"), ROUND_HALF_UP))

    def for_market(self, market: str) -> EuStockFees | UsStockFees:
        if market == "EU":
            return self.stock_eu
        if market == "US":
            return self.stock_us
        raise ValueError(f"no cost schedule for market {market!r}")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CostSchedule:
        def pick(section: str, typ: type[Any]) -> Any:
            fields = typ.__dataclass_fields__
            return typ(**{k: v for k, v in d[section].items() if k in fields})

        return cls(
            name=str(d["name"]),
            stock_eu=pick("stock_eu", EuStockFees),
            stock_us=pick("stock_us", UsStockFees),
            fx=pick("fx", FxFees),
            round_to_cents=bool(d.get("round_to_cents", False)),
            transaction_taxes=d.get("transaction_taxes", {}),
        )

    @classmethod
    def from_yaml(cls, path: Path) -> CostSchedule:
        return cls.from_dict(yaml.safe_load(path.read_text(encoding="utf-8")))
