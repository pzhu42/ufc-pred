import math


def valid_american(odds) -> bool:
    try:
        value = float(odds)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and abs(value) >= 100


def american_to_implied(odds: float) -> float:
    value = float(odds)
    if not valid_american(value):
        raise ValueError(f"impossible American odds: {odds}")
    if value > 0:
        return 100 / (value + 100)
    return (-value) / ((-value) + 100)


def american_to_decimal(odds: float) -> float:
    return 1 / american_to_implied(odds)


def implied_to_decimal(probability: float) -> float:
    if not 0 < probability < 1:
        raise ValueError(f"implied probability out of range: {probability}")
    return 1 / probability


def closing_midpoint(low: float, high: float) -> float:
    return (american_to_implied(low) + american_to_implied(high)) / 2


def remove_margin(p1: float, p2: float) -> tuple[float, float, float]:
    total = p1 + p2
    if total <= 0:
        raise ValueError("implied probabilities must be positive")
    return p1 / total, p2 / total, total - 1
