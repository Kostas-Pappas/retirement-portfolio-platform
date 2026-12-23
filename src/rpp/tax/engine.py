"""Greek tax on a ledger's realised gains and distributions, year by year (step 5.5).

* Distributions: ``max(0, rate x gross - tax withheld at source)`` per payment. The credit never
  exceeds the Greek tax on the same payment (art. 9), so excess withholding is a lasting cost.
* Gains: per calendar year and per rate, gains less recognised losses, less losses carried forward
  (oldest first, for ``carry_forward_years``). With ``losses_eu_eea_only`` a loss on an instrument
  from outside the EU/EEA is not recognised at all. Gains and losses at a 0% rate are ignored: an
  exempt loss is not deductible.
* The year's tax is owed from the moment it arises, so it lowers NAV at once, and is paid on the
  last weekday of ``payment_month`` of the next year (the first ledger day on or after it).

Not tax advice. Every rate and rule comes from the tax config, with its grade.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta

from rpp.tax.model import TaxProfile, TaxScenario


@dataclass(frozen=True)
class Assessment:
    year: int
    gains_net_eur: float  # taxable gains after losses and carry-forwards, all rates
    gains_tax_eur: float
    distributions_eur: float  # gross distributions taxed at a positive rate
    withholding_eur: float  # withheld at source on them
    distributions_tax_eur: float  # Greek top-up after the credit
    losses_carried_eur: float  # recognised losses left for later years
    due: date

    @property
    def tax_eur(self) -> float:
        return self.gains_tax_eur + self.distributions_tax_eur


@dataclass
class _Year:
    gains: dict[float, float] = field(default_factory=dict)  # rate -> gains outside the loss pool
    pool: dict[float, float] = field(default_factory=dict)  # rate -> gains net of recognised losses
    dist: float = 0.0
    wht: float = 0.0
    dist_tax: float = 0.0


def payment_date(year: int, month: int) -> date:
    """Last weekday of ``month`` in the year after ``year``."""
    first_next = date(year + 2, 1, 1) if month == 12 else date(year + 1, month + 1, 1)
    d = first_next - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


class TaxBook:
    """Collects one portfolio's taxable events under one scenario. Days must not go backwards."""

    def __init__(self, scenario: TaxScenario, profiles: Mapping[str, TaxProfile]) -> None:
        self.scenario = scenario
        self.profiles = dict(profiles)
        self._year: int | None = None
        self._cur = _Year()
        self._carry: dict[float, list[tuple[int, float]]] = {}  # rate -> [(loss year, amount)]
        self.unpaid: list[Assessment] = []
        self.closed: list[Assessment] = []

    # ---- events --------------------------------------------------------------------------
    def advance(self, d: date) -> None:
        """Move to day ``d``: years that ended before it are assessed and become payable."""
        if self._year is None:
            self._year = d.year
        if d.year < self._year:
            raise ValueError(f"tax book is in {self._year}, got {d}")
        while self._year < d.year:
            a, self._carry = self._assess(self._year, self._cur)
            self.closed.append(a)
            if a.tax_eur > 0:
                self.unpaid.append(a)
            self._cur = _Year()
            self._year += 1

    def record_gain(self, d: date, instrument: str, gain_eur: float) -> float:
        """Book a realised gain or loss; returns the scenario's rate on it."""
        self.advance(d)
        return self._add_gain(self._cur, instrument, gain_eur)

    def _add_gain(self, y: _Year, instrument: str, gain: float) -> float:
        p = self.profiles[instrument]
        rate = self.scenario.rules[p.tax_class].gains
        if rate > 0:
            if p.eu_eea or not self.scenario.losses_eu_eea_only:
                y.pool[rate] = y.pool.get(rate, 0.0) + gain
            elif gain > 0:
                y.gains[rate] = y.gains.get(rate, 0.0) + gain
        return rate

    def record_distribution(
        self, d: date, instrument: str, gross_eur: float, withheld_eur: float
    ) -> float:
        """Book a paid distribution; returns the Greek tax on it after the credit."""
        self.advance(d)
        rate = self.scenario.rules[self.profiles[instrument].tax_class].distributions
        if rate <= 0:
            return 0.0
        tax = max(0.0, rate * gross_eur - withheld_eur)
        self._cur.dist += gross_eur
        self._cur.wht += withheld_eur
        self._cur.dist_tax += tax
        return tax

    # ---- assessment ----------------------------------------------------------------------
    def _assess(
        self, year: int, y: _Year
    ) -> tuple[Assessment, dict[float, list[tuple[int, float]]]]:
        carry: dict[float, list[tuple[int, float]]] = {}
        net = tax = 0.0
        for rate in sorted({*y.gains, *y.pool, *self._carry}):
            pool = y.pool.get(rate, 0.0)
            left = []
            for loss_year, amount in self._carry.get(rate, []):
                if year - loss_year > self.scenario.carry_forward_years:
                    continue  # expired
                used = min(amount, max(pool, 0.0))
                pool -= used
                if amount - used > 0:
                    left.append((loss_year, amount - used))
            if pool < 0:
                left.append((year, -pool))
            if left:
                carry[rate] = left
            base = max(pool, 0.0) + y.gains.get(rate, 0.0)
            net += base
            tax += rate * base
        # A loss of ``year`` is usable up to year + carry_forward_years; older ones are gone.
        last = self.scenario.carry_forward_years
        kept = sum(a for v in carry.values() for ly, a in v if year + 1 - ly <= last)
        a = Assessment(
            year, net, tax, y.dist, y.wht, y.dist_tax, kept,
            payment_date(year, self.scenario.payment_month),
        )  # fmt: skip
        return a, carry

    def current(self) -> Assessment | None:
        """The running year as if it ended now."""
        return None if self._year is None else self._assess(self._year, self._cur)[0]

    def liability(self) -> float:
        """Greek tax owed but not paid: earlier years plus the running year so far."""
        cur = self.current()
        return sum(a.tax_eur for a in self.unpaid) + (cur.tax_eur if cur else 0.0)

    def latent(self, gains_eur: Mapping[str, float]) -> float:
        """Extra Greek tax if every position were sold now with these gains (EUR, signed)."""
        if self._year is None:
            return 0.0
        y = _Year(
            dict(self._cur.gains), dict(self._cur.pool),
            self._cur.dist, self._cur.wht, self._cur.dist_tax,
        )  # fmt: skip
        for sid, g in gains_eur.items():
            self._add_gain(y, sid, g)
        now = self._assess(self._year, self._cur)[0].tax_eur
        return self._assess(self._year, y)[0].tax_eur - now

    def pay_due(self, d: date) -> list[Assessment]:
        """Assessments to pay on ledger day ``d`` (due on or before it); they leave the debt."""
        self.advance(d)
        due = [a for a in self.unpaid if a.due <= d]
        self.unpaid = [a for a in self.unpaid if a.due > d]
        return due
