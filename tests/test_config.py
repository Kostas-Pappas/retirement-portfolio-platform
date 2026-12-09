from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from rpp.config import InflationIndex, Mandate, RebalanceFrequency, TaxScenarioId
from rpp.config.loader import load_settings


def test_mandate_defaults_match_baseline() -> None:
    m = Mandate()
    assert m.initial_capital_eur == 400_000
    assert m.horizon_years == 20
    assert (m.etf_sleeve_weight, m.stock_sleeve_weight) == (0.80, 0.20)
    assert m.base_currency == "EUR"
    assert m.inflation_index is InflationIndex.EA_HICP
    assert m.rebalance_frequency is RebalanceFrequency.QUARTERLY
    assert m.default_tax_scenario is TaxScenarioId.CUSTOM


def test_tax_scenario_ids_are_stable_strings() -> None:
    assert [s.value for s in TaxScenarioId] == [
        "TAX-CUSTOM",
        "TAX-BASE",
        "TAX-UCITS-DENIED",
        "TAX-ART5B",
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"etf_sleeve_weight": 0.7, "stock_sleeve_weight": 0.2},
        {"horizon_years": 30},
        {"base_currency": "USD"},
        {"unknown_field": 1},
    ],
)
def test_mandate_rejects_invalid(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Mandate(**kwargs)  # type: ignore[arg-type]


def test_example_settings_load(tmp_path: Path) -> None:
    src = Path(__file__).parents[1] / "config" / "settings.example.yaml"
    dst = tmp_path / "cfg" / "settings.yaml"
    dst.parent.mkdir()
    dst.write_text(src.read_text())
    s = load_settings(dst)
    assert s.workspace.root == (tmp_path / "workspace").resolve()
    assert s.mandate.default_tax_scenario is TaxScenarioId.CUSTOM
