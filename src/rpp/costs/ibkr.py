"""IBKR Tiered commissions and fees (step 5.3 subset: EU stocks/ETFs, US stocks, spot FX).

Amounts are not rounded: the ledger keeps full precision and reports to the cent.
"""

from __future__ import annotations

from dataclasses import dataclass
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

    def cost(self, units: float, price: float, *, sell: bool = False) -> float:
        value = abs(units) * price
        commission = min(max(value * self.rate, self.min_per_order), self.max_per_order)
        return commission + value * self.exchange_fee_rate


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
        )

    @classmethod
    def from_yaml(cls, path: Path) -> CostSchedule:
        return cls.from_dict(yaml.safe_load(path.read_text(encoding="utf-8")))
