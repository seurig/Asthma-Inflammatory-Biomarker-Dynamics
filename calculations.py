"""Transparent, unit-aware transformations of literature-reported values.

Inputs are supplied from notebook cells; this module contains no study observations
or fitted medication coefficients. A calculated quantity is not a fitted coefficient.
"""

import math
from statistics import mean


def loss_rate_from_mean_lifespan(lifespan_days: float) -> float:
    """Exponential first-order loss rate (1/day) from mean lifespan (days)."""
    if lifespan_days <= 0:
        raise ValueError("lifespan_days must be positive")
    return 1.0 / lifespan_days


def rates_by_fraction(total_rate: float, recruitment_fraction: float = 0.8) -> dict:
    """Assumed, not fitted, split of loss into tissue recruitment and death."""
    if total_rate < 0 or not 0 <= recruitment_fraction <= 1:
        raise ValueError("total_rate must be nonnegative and fraction within [0,1]")
    return {"be_tissue_recruitment_baseline": total_rate * recruitment_fraction,
            "be_death_baseline": total_rate * (1 - recruitment_fraction)}


def daily_retention_from_half_life(half_life_days: float) -> float:
    """Daily latent-exposure retention for first-order decay (not full SC PK)."""
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    return 2.0 ** (-1.0 / half_life_days)


def daily_retention_from_decay_rate(rate_per_day: float) -> float:
    if rate_per_day < 0:
        raise ValueError("rate_per_day must be nonnegative")
    return math.exp(-rate_per_day)


def response_rates_from_half_lives_hours(hours) -> tuple[float, ...]:
    """FeNO relaxation rates per day from response half-lives (hours)."""
    if any(h <= 0 for h in hours):
        raise ValueError("half-lives must be positive")
    return tuple(math.log(2.0) / (h / 24.0) for h in hours)


def mean_response_rate_from_half_lives_hours(hours) -> float:
    return mean(response_rates_from_half_lives_hours(hours))


def trigger_for_trough_activity(activity: float, retention: float, interval_days: int) -> float:
    """Arbitrary normalized dose giving requested single-dose trough activity.

    This is a model exposure convention, not a measured receptor occupancy.
    """
    if not 0 < activity < 1 or not 0 < retention <= 1 or interval_days < 0:
        raise ValueError("Require 0<activity<1, 0<retention<=1 and interval_days>=0")
    return -math.log1p(-activity) / (retention ** interval_days)


def daily_steady_activity(retention: float, trigger_exposure: float) -> float:
    if not 0 <= retention < 1 or trigger_exposure < 0:
        raise ValueError("Invalid daily exposure parameters")
    return -math.expm1(-trigger_exposure / (1.0 - retention))


def steady_release_delta(target_ratio: float, baseline_release: float, activity: float) -> float:
    """Infer release delta from a steady BEC ratio, assuming no other rate changes."""
    if not 0 < target_ratio <= 1 or baseline_release <= 0 or activity <= 0:
        raise ValueError("Invalid ratio/baseline/activity")
    return baseline_release * (target_ratio - 1.0) / activity
