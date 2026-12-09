"""Configuration models.

Defaults follow the frozen specification baseline 2026-12-09-v1.0.1. Every default here can
be overridden in YAML. Nothing investment-relevant is hardcoded elsewhere.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TaxScenarioId(StrEnum):
    """Stable tax-scenario identifiers (spec v1.0.1 section 1). Never refer to them by number."""

    CUSTOM = "TAX-CUSTOM"
    BASE = "TAX-BASE"
    UCITS_DENIED = "TAX-UCITS-DENIED"
    ART5B = "TAX-ART5B"


class InflationIndex(StrEnum):
    """Deflator for real returns (A-13, E-11). Euro-area HICP is the default."""

    EA_HICP = "EA_HICP"
    GR_HICP = "GR_HICP"


class RebalanceFrequency(StrEnum):
    NONE = "none"
    ANNUAL = "annual"
    SEMIANNUAL = "semiannual"
    QUARTERLY = "quarterly"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Mandate(_Frozen):
    """Client mandate (Phase 1, section 2)."""

    initial_capital_eur: float = Field(400_000.0, gt=0)
    horizon_years: int = Field(20, ge=15, le=25)
    etf_sleeve_weight: float = Field(0.80, ge=0.0, le=1.0)
    stock_sleeve_weight: float = Field(0.20, ge=0.0, le=1.0)
    base_currency: str = Field("EUR", pattern="^EUR$")
    inflation_index: InflationIndex = InflationIndex.EA_HICP
    rebalance_frequency: RebalanceFrequency = RebalanceFrequency.QUARTERLY
    default_tax_scenario: TaxScenarioId = TaxScenarioId.CUSTOM

    @model_validator(mode="after")
    def _sleeves_sum_to_one(self) -> Mandate:
        total = self.etf_sleeve_weight + self.stock_sleeve_weight
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"sleeve weights must sum to 1, got {total}")
        return self


class Workspace(_Frozen):
    """Location of a workspace: one folder holding the catalog, bundles, runs and snapshots."""

    root: Path

    @property
    def catalog_path(self) -> Path:
        return self.root / "catalog.sqlite"

    @property
    def bundles_dir(self) -> Path:
        return self.root / "bundles"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def staging_dir(self) -> Path:
        return self.runs_dir / "_staging"

    @property
    def snapshots_dir(self) -> Path:
        return self.root / "snapshots"


class Settings(_Frozen):
    workspace: Workspace
    mandate: Mandate = Mandate()
