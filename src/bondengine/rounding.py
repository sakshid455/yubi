"""Centralized ``Decimal`` precision and rounding policy for the pricing engine.

Policy:
    - All intermediate calculations (year fractions, discount factors, per-cashflow
      present values, and accrued interest) run in Python's ``Decimal`` with
      ``WORKING_PRECISION = 28`` significant digits and ``ROUND_HALF_EVEN``.
    - ``PriceResult`` preserves full working precision so invariants such as
      ``dirty == clean + accrued`` and ``sum(pv_breakdown) == dirty`` hold
      without quantization drift.
    - Display / reporting helpers ``quantize_price`` (8 decimal places) and
      ``quantize_cash`` (2 decimal places) use ``ROUND_HALF_EVEN`` (banker's rounding).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

WORKING_PRECISION = 28
ROUNDING_MODE = ROUND_HALF_EVEN

PRICE_QUANT = Decimal("0.00000001")
CASH_QUANT = Decimal("0.01")


@contextmanager
def working_context() -> Iterator[Context]:
    """Context manager enforcing the engine's standard ``Decimal`` precision and rounding."""
    with localcontext() as ctx:
        ctx.prec = WORKING_PRECISION
        ctx.rounding = ROUNDING_MODE
        yield ctx


def quantize_price(value: Decimal, quant: Decimal = PRICE_QUANT) -> Decimal:
    """Round a price or yield metric using ``ROUND_HALF_EVEN``."""
    return value.quantize(quant, rounding=ROUNDING_MODE)


def quantize_cash(value: Decimal, quant: Decimal = CASH_QUANT) -> Decimal:
    """Round a currency cash amount using ``ROUND_HALF_EVEN``."""
    return value.quantize(quant, rounding=ROUNDING_MODE)
