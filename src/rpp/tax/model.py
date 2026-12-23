"""Tax profiles, scenarios and withholding rates, read from ``config/tax/*.yaml`` (B-03, B-07).

Nothing about tax is hardcoded: rates, grades and notes come from the file. A result that depends
on a rule graded CONFIRM must show it (:meth:`TaxConfig.flags`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from rpp.config.models import TaxScenarioId
from rpp.tax.lots import LotMethod

# Countries whose losses count under the art. 27 rule quoted in POL.1032/2015 (EU and EEA).
EU_EEA = frozenset(
    {"AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "ES", "FI", "FR", "GR", "HR", "HU", "IE",
     "IS", "IT", "LI", "LT", "LU", "LV", "MT", "NL", "NO", "PL", "PT", "RO", "SE", "SI", "SK"}
)  # fmt: skip


class TaxClass(StrEnum):
    UCITS_ETF = "ucits_etf"
    GOLD_ETC = "gold_etc"
    NON_UCITS_FUND = "non_ucits_fund"
    FOREIGN_STOCK = "foreign_stock"
    GREEK_STOCK = "greek_stock"


class Grade(StrEnum):
    VERIFIED = "VERIFIED"
    SUPPORTED = "SUPPORTED"
    CONFIRM = "CONFIRM"


STOCKS = (TaxClass.FOREIGN_STOCK, TaxClass.GREEK_STOCK)
FUND_COLUMN = {"IE": "fund_ie", "LU": "fund_lu"}


@dataclass(frozen=True)
class Rule:
    gains: float
    distributions: float
    grade: Grade
    note: str = ""


@dataclass(frozen=True)
class TaxScenario:
    id: TaxScenarioId
    label: str
    rules: Mapping[TaxClass, Rule]
    lot_method: LotMethod
    lot_method_grade: Grade
    payment_month: int  # month of the following year in which the year's tax is paid
    losses_eu_eea_only: bool
    carry_forward_years: int


@dataclass(frozen=True)
class TaxProfile:
    """One instrument's tax facts (B-07). ``country`` is the fund's or company's domicile."""

    id: str
    tax_class: TaxClass
    country: str
    withholding_rate: float  # on distributions to a Greek-resident individual
    withholding_grade: Grade

    @property
    def eu_eea(self) -> bool:
        return self.country in EU_EEA


@dataclass(frozen=True)
class TaxConfig:
    version: str
    scenarios: Mapping[TaxScenarioId, TaxScenario]
    withholding: Mapping[str, Mapping[str, Any]]
    default_withholding: float

    def withholding_rate(self, country: str, holder: str = "individual") -> tuple[float, Grade]:
        """Rate withheld by ``country`` on a dividend to ``holder`` (a column of the table)."""
        row = self.withholding.get(country)
        if row is None:
            return self.default_withholding, Grade.CONFIRM
        return float(row.get(holder, row["individual"])), Grade(row["grade"])

    def profile(self, sid: str, tax_class: TaxClass | str, country: str) -> TaxProfile:
        """Funds and ETCs of Ireland, Luxembourg and Germany: nothing is withheld on payments to a
        Greek holder (ASSUMPTION for Germany's ETC, which pays nothing). Shares and US funds: the
        country table."""
        cls = TaxClass(tax_class)
        if (cls is TaxClass.GREEK_STOCK) != (cls in STOCKS and country == "GR"):
            raise ValueError(f"{sid}: class {cls} does not fit country {country}")
        if cls in (TaxClass.UCITS_ETF, TaxClass.GOLD_ETC):
            return TaxProfile(sid, cls, country, 0.0, Grade.CONFIRM)
        rate, grade = self.withholding_rate(country)
        return TaxProfile(sid, cls, country, rate, grade)

    def flags(self, scenario: TaxScenarioId, profiles: Iterable[TaxProfile]) -> pd.DataFrame:
        """Every rule a result depends on, with its grade. ``confirm`` marks the unconfirmed ones,
        which must be shown next to the result (specification §4)."""
        sc = self.scenarios[scenario]
        rows = [
            {"item": "cost basis", "applies_to": "all", "value": sc.lot_method.value,
             "grade": sc.lot_method_grade.value, "note": ""}
        ]  # fmt: skip
        for p in profiles:
            r = sc.rules[p.tax_class]
            rows.append(
                {"item": f"rule {p.tax_class}", "applies_to": p.id,
                 "value": f"gains {r.gains:.1%}, distributions {r.distributions:.1%}",
                 "grade": r.grade.value, "note": r.note}
            )  # fmt: skip
            rows.append(
                {"item": f"withholding {p.country}", "applies_to": p.id,
                 "value": f"{p.withholding_rate:.3%}", "grade": p.withholding_grade.value,
                 "note": ""}
            )  # fmt: skip
        df = pd.DataFrame(rows)
        df["confirm"] = df["grade"] == Grade.CONFIRM.value
        df.insert(0, "scenario", scenario.value)
        return df


def _rate(x: Any, where: str) -> float:
    v = float(x)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"{where}: rate {v} is not a fraction between 0 and 1")
    return v


def _merge(sid: str, raw: Mapping[str, Any], seen: tuple[str, ...] = ()) -> dict[str, Any]:
    if sid in seen:
        raise ValueError(f"tax scenarios inherit in a circle: {' -> '.join((*seen, sid))}")
    if sid not in raw:
        raise ValueError(f"unknown tax scenario {sid}")
    own = dict(raw[sid])
    parent = own.pop("inherits", None)
    if parent is None:
        return own
    base = _merge(str(parent), raw, (*seen, sid))
    rules = {**base.get("rules", {}), **own.pop("rules", {})}
    return {**base, **own, "rules": rules}


def _scenario(sid: str, d: Mapping[str, Any]) -> TaxScenario:
    rules = {}
    for k, r in d["rules"].items():
        where = f"{sid}/{k}"
        rules[TaxClass(k)] = Rule(
            _rate(r["gains"], where), _rate(r["distributions"], where),
            Grade(r["grade"]), str(r.get("note", "")),
        )  # fmt: skip
    missing = set(TaxClass) - set(rules)
    if missing:
        raise ValueError(f"{sid}: no rule for {sorted(missing)}")
    month = int(d["payment_month"])
    if not 1 <= month <= 12:
        raise ValueError(f"{sid}: payment_month {month}")
    losses = d["losses"]
    if losses["recognised"] not in ("eu_eea", "all"):
        raise ValueError(f"{sid}: losses recognised must be eu_eea or all")
    return TaxScenario(
        id=TaxScenarioId(sid),
        label=str(d["label"]),
        rules=rules,
        lot_method=LotMethod(d["lot_method"]),
        lot_method_grade=Grade(d["lot_method_grade"]),
        payment_month=month,
        losses_eu_eea_only=losses["recognised"] == "eu_eea",
        carry_forward_years=int(losses["carry_forward_years"]),
    )


def load_tax_config(path: Path) -> TaxConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    sc = raw["scenarios"]
    missing = {s.value for s in TaxScenarioId} - set(sc)
    if missing:
        raise ValueError(f"tax scenarios missing: {sorted(missing)}")
    wht = dict(raw["withholding"])
    default = _rate(wht.pop("default"), "withholding default")
    for country, row in wht.items():
        if not isinstance(country, str):
            raise ValueError(f"withholding country {country!r} is not text (quote NO)")
        for k, v in row.items():
            if k != "grade":
                _rate(v, f"withholding {country}/{k}")
    return TaxConfig(
        version=str(raw["version"]),
        scenarios={TaxScenarioId(s): _scenario(s, _merge(s, sc)) for s in sc},
        withholding=wht,
        default_withholding=default,
    )
