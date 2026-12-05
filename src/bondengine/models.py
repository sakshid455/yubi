"""Pydantic v2 domain models for bond term sheets and cashflow schedules."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from bondengine.errors import InvalidTermSheet

VALID_FREQUENCIES = frozenset({0, 1, 2, 4, 12})


class AmortizationItem(BaseModel):
    """Scheduled principal repayment event prior to or at maturity.

    Attributes:
        payment_date: Unadjusted or scheduled principal amortization date.
        principal_pct: Percentage of original face value repaid on ``payment_date``
            (0 < pct <= 100).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    payment_date: date
    principal_pct: Decimal = Field(gt=Decimal("0"), le=Decimal("100"))


class StepUpItem(BaseModel):
    """Scheduled coupon rate change effective from a given date.

    Attributes:
        effective_date: Date from which the new annual coupon rate applies.
        coupon_rate: Annualized nominal coupon rate as a decimal
            (e.g. ``Decimal('0.065')`` for 6.5%).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    effective_date: date
    coupon_rate: Decimal = Field(ge=Decimal("0"))


class TermSheet(BaseModel):
    """Canonical fixed-income bond term sheet.

    Represents the contractual terms required to generate deterministic cashflow
    schedules, compute accrued interest, and price the instrument.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    isin: str | None = None
    name: str | None = None
    face_value: Decimal = Field(gt=Decimal("0"), le=Decimal("1e18"))
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal = Field(ge=Decimal("0"))
    frequency: int
    day_count: str = Field(min_length=1)
    business_day_convention: str = Field(default="FOLLOWING", min_length=1)
    calendar: str = Field(default="WEEKEND_ONLY", min_length=1)
    settlement_days: int = Field(default=2, ge=0)
    redemption_pct: Decimal = Field(default=Decimal("100"), gt=Decimal("0"))
    end_of_month: bool = False
    first_coupon_date: date | None = None
    amortization: list[AmortizationItem] | None = None
    step_up: list[StepUpItem] | None = None
    ex_coupon_days: int | None = Field(default=None, ge=0)

    @field_validator("frequency")
    @classmethod
    def _validate_frequency(cls, value: int) -> int:
        if value not in VALID_FREQUENCIES:
            raise ValueError(
                f"frequency must be one of {sorted(VALID_FREQUENCIES)} "
                f"(0 for zero-coupon), got {value}"
            )
        return value

    @field_validator("isin", "name", "day_count", "business_day_convention", "calendar")
    @classmethod
    def _strip_non_empty(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("string identifier cannot be empty or whitespace")
        return stripped

    @model_validator(mode="after")
    def _validate_invariants(self) -> TermSheet:
        if not self.isin and not self.name:
            raise ValueError("at least one of 'isin' or 'name' must be provided")

        if self.maturity_date <= self.issue_date:
            raise ValueError(
                f"maturity_date ({self.maturity_date}) must be strictly after "
                f"issue_date ({self.issue_date})"
            )

        if self.frequency == 0 and self.coupon_rate != Decimal("0"):
            raise ValueError("zero-coupon bond (frequency=0) must have coupon_rate == 0")

        if self.first_coupon_date is not None and not (
            self.issue_date < self.first_coupon_date <= self.maturity_date
        ):
            raise ValueError(
                f"first_coupon_date ({self.first_coupon_date}) must satisfy "
                f"issue_date < first_coupon_date <= maturity_date"
            )

        if self.amortization is not None:
            prev_date: date | None = None
            total_pct = Decimal("0")
            for item in self.amortization:
                if not (self.issue_date < item.payment_date <= self.maturity_date):
                    raise ValueError(
                        f"amortization payment_date ({item.payment_date}) must be in "
                        f"(issue_date, maturity_date]"
                    )
                if prev_date is not None and item.payment_date <= prev_date:
                    raise ValueError("amortization dates must be strictly increasing")
                prev_date = item.payment_date
                total_pct += item.principal_pct
            if total_pct > Decimal("100"):
                raise ValueError(
                    f"total amortization principal_pct ({total_pct}) cannot exceed 100"
                )

        if self.step_up is not None:
            prev_date = None
            for item in self.step_up:
                if not (self.issue_date < item.effective_date <= self.maturity_date):
                    raise ValueError(
                        f"step_up effective_date ({item.effective_date}) must be in "
                        f"(issue_date, maturity_date]"
                    )
                if prev_date is not None and item.effective_date <= prev_date:
                    raise ValueError("step_up dates must be strictly increasing")
                prev_date = item.effective_date

        return self

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TermSheet:
        """Parse and validate a term sheet dictionary, raising InvalidTermSheet on error."""
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            raise InvalidTermSheet(str(exc)) from exc
