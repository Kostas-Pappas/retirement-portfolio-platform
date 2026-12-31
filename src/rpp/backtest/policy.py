"""Target-weight policy: invests cash, rebalances on a rule, and sells to raise cash (step 5.6).

* Amounts are set from the values at the previous close and the day's cash, and filled at the
  day's close moved by half the spread: nothing is decided on a price that is not yet known, except
  the number of units that a EUR amount buys.
* Fractional units are allowed (ASSUMPTION: with EUR 400,000 whole units change little).
* A scheduled rebalance is done on the first day of the period on which every target trades.
* Between rebalances, new cash of at least ``min_trade_eur`` goes to the positions furthest below
  target. Without such cash and outside the schedule nothing is traded.
* Cash for a withdrawal or a tax bill comes from the positions furthest above target. ASSUMPTION:
  the sale settles the same day; in practice it is made two or three days earlier.
* EUR instruments only.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date

from rpp.backtest.ledger import Instrument, Trade, View
from rpp.costs.ibkr import CostSchedule
from rpp.costs.spread import SpreadModel
from rpp.portfolio.definitions import MONTHS, Check, RebalanceRule

CUSHION_EUR = 0.02  # fees are rounded to the cent


def period(rule: RebalanceRule, d: date) -> int | None:
    """Number of the check period that ``d`` is in; None if the rule has no periods."""
    if rule.check not in MONTHS:
        return None
    return (d.year * 12 + d.month - 1 - rule.offset_months) // MONTHS[rule.check]


class TargetWeights:
    """A :class:`rpp.backtest.ledger.Policy` that holds target weights, fixed or per a schedule."""

    def __init__(
        self,
        targets: Mapping[str, float],
        rule: RebalanceRule,
        instruments: Mapping[str, Instrument],
        costs: CostSchedule,
        spreads: SpreadModel,
        min_trade_eur: float = 0.0,
        schedule: Mapping[date, Mapping[str, float]] | None = None,
    ) -> None:
        """``schedule``: new targets by the first day they are known. They are taken over at the
        next rebalance, never in between; ``targets`` then only names the instruments. With
        ``Check.SCHEDULE`` each new entry is itself the reason to rebalance."""
        foreign = [s for s in targets if instruments[s].currency != "EUR"]
        if foreign:
            raise ValueError(f"only EUR instruments are supported, got {foreign}")
        for t in (targets, *(schedule or {}).values()):
            if abs(sum(t.values()) - 1.0) > 1e-9 or set(t) != set(targets):
                raise ValueError("target weights must sum to 1 and name the same instruments")
        if rule.check is Check.SCHEDULE and not schedule:
            raise ValueError("a schedule check needs a schedule")
        self.targets = dict(targets)
        self.rule = rule
        self.min_trade_eur = min_trade_eur
        self.rebalances: list[date] = []
        self.applied: dict[date, dict[str, float]] = {}  # targets by the day they were taken over
        self._schedule = dict(schedule or {})
        self._inst = instruments
        self._costs = costs
        self._spreads = spreads
        self._done: int | None = None  # the last period looked at
        self._taken: date | None = None  # the schedule entry in force
        self._started = False

    # ---- fills ---------------------------------------------------------------------------
    def _fee(self, sid: str, units: float, price: float, sell: bool) -> float:
        inst = self._inst[sid]
        fee = self._costs.order_cost(inst.market, units, price, sell=sell)
        duty = self._costs.transaction_tax(inst.share_country, units * price, sell=sell)
        return fee + duty

    def _buy(self, v: View, sid: str, budget: float) -> Trade | None:
        """Buy for ``budget`` EUR, costs included."""
        price = self._spreads.execution_price(sid, v.closes[sid], sell=False)
        net = budget
        for _ in range(4):  # the fee depends on the amount; it moves by cents
            net = budget - self._fee(sid, net / price, price, False) - CUSHION_EUR
            if net <= 0:
                return None
        return Trade(v.day, sid, net / price, price)

    def _sell(self, v: View, sid: str, amount: float, held: float) -> tuple[Trade, float]:
        """Sell for ``amount`` EUR before fees (at most ``held`` units); returns the cash."""
        price = self._spreads.execution_price(sid, v.closes[sid], sell=True)
        units = min(amount / price, held)
        return Trade(v.day, sid, -units, price), units * price - self._fee(sid, units, price, True)

    # ---- ledger hooks --------------------------------------------------------------------
    def raise_cash(self, view: View, need_eur: float) -> list[Trade]:
        held = {s: x for s, x in view.values.items() if x > 0 and s in view.closes}
        after = sum(view.values.values()) - need_eur
        excess = {s: max(x - self.targets.get(s, 0.0) * after, 0.0) for s, x in held.items()}
        whole = sum(excess.values())
        # Each position's part of the need by its excess, then whatever is still missing (a price
        # fell since the previous close, or a position does not trade today) from the largest.
        plan = [(s, need_eur * x / whole) for s, x in excess.items() if x > 0]
        plan += [(s, need_eur) for s in sorted(held, key=lambda s: -held[s])]
        left = dict(view.units)
        out: list[Trade] = []
        got = 0.0
        for sid, part in plan:
            net = min(part, need_eur - got)
            if net <= 1e-9 or left[sid] <= 0:
                continue
            price = self._spreads.execution_price(sid, view.closes[sid], sell=True)
            fee = self._fee(sid, net / price, price, True)
            trade, cash = self._sell(view, sid, net + fee + CUSHION_EUR, left[sid])
            out.append(trade)
            left[sid] += trade.units
            got += cash
        if got < need_eur - 1e-9:
            raise ValueError(f"{view.day}: cannot raise {need_eur:.2f} EUR, only {got:.2f}")
        return out

    def orders(self, view: View) -> list[Trade]:
        if not all(s in view.closes for s in self.targets):
            return []
        total = sum(view.values.values()) + view.cash_eur
        if total <= 0:
            return []
        if not self._started:
            self._started = True
            self._done = period(self.rule, view.day)
            self._retarget(view.day)
            return self._invest(view, total)
        if self._due(view, total):
            self.rebalances.append(view.day)
            self._retarget(view.day)
            return self._rebalance(view, total)
        if view.cash_eur >= max(self.min_trade_eur, 1.0):
            return self._invest(view, total)
        return []

    def _entry(self, day: date) -> date:
        known = [d for d in self._schedule if d <= day]
        if not known:
            raise ValueError(f"{day}: no target weights known yet")
        return max(known)

    def _latest(self, day: date) -> dict[str, float]:
        return dict(self._schedule[self._entry(day)]) if self._schedule else self.targets

    def _retarget(self, day: date) -> None:
        if self._schedule:
            self._taken = self._entry(day)
        self.targets = self._latest(day)
        self.applied[day] = dict(self.targets)

    def _due(self, v: View, total: float) -> bool:
        if self.rule.check is Check.NONE:
            return False
        if self.rule.check is Check.SCHEDULE:
            return self._entry(v.day) != self._taken
        if self.rule.check is not Check.DAILY:
            p = period(self.rule, v.day)
            if p == self._done:
                return False
            self._done = p
        limit, rel = self.rule.threshold_abs, self.rule.threshold_rel
        if limit is None and rel is None:
            return True
        targets = self._latest(v.day)  # the ones a trade today would go to
        off = {s: abs(v.values.get(s, 0.0) / total - w) for s, w in targets.items()}
        return any(
            (limit is not None and off[s] > limit) or (rel is not None and off[s] > rel * w)
            for s, w in targets.items()
        )

    def _rebalance(self, v: View, total: float) -> list[Trade]:
        out = []
        cash = v.cash_eur
        for sid, value in v.values.items():
            over = value - self.targets.get(sid, 0.0) * total
            if over > 0 and over >= self.min_trade_eur and sid in v.closes:
                trade, got = self._sell(v, sid, over, v.units[sid])
                out.append(trade)
                cash += got
        return out + self._buys(v, total, cash)

    def _invest(self, v: View, total: float) -> list[Trade]:
        return self._buys(v, total, v.cash_eur)

    def _buys(self, v: View, total: float, cash: float) -> list[Trade]:
        """Spend ``cash`` on the positions below target, in proportion to what each lacks."""
        lack = {s: max(w * total - v.values.get(s, 0.0), 0.0) for s, w in self.targets.items()}
        small = [s for s, x in lack.items() if x < self.min_trade_eur]
        if len(small) < len(lack):
            lack = {s: x for s, x in lack.items() if s not in small}
        whole = sum(lack.values())
        if whole <= 0 or cash < max(self.min_trade_eur, 1.0):
            return []
        trades = [self._buy(v, s, cash * x / whole) for s, x in lack.items() if x > 0]
        return [t for t in trades if t is not None]
