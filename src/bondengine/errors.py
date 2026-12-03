"""Typed domain exceptions for the bond pricing engine."""


class BondEngineError(Exception):
    """Base exception for all bond pricing engine errors."""


class InvalidTermSheet(BondEngineError):
    """Raised when a bond term sheet violates structural or financial invariants."""


class SolverError(BondEngineError):
    """Raised when a numerical root-finding or curve-bootstrapping solver fails to converge."""


class CalendarError(BondEngineError):
    """Raised when an unknown holiday calendar or invalid business-day adjustment is requested."""
