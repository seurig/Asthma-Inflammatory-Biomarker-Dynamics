"""Literature-calibration optimizers for the airway-inflammation model.

Clinical observations, chosen endpoints, dose assumptions and fitted coefficients
belong in the notebook; this module handles only repeatable simulations/optimization.
All functions return dictionaries with named fitted parameters and diagnostics.
No mutation of routes.py or patient.py occurs here.
"""

from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np
from scipy.optimize import brentq, least_squares

from patient import Patient
from routes import (RouteEffect, Benralizumab, Dupilumab, Mepolizumab,
                    Depemokimab, Tezepelumab, OCS)
from simulation import simulate_regimen
from calculations import daily_steady_activity, steady_release_delta


@dataclass(frozen=True)
class ICSFit(RouteEffect):
    """Fit ICS without ICS.__post_init__ overwriting provisional coefficients."""
    be_marrow_release_delta: float = 0.0
    feno_drive_delta: float = 0.0
    exposure_retention: float = 0.05
    trigger_exposure: float = 1.0


def fit_benralizumab(*, baseline_bec: float, day3_ratio: float,
                     day28_ratio: float, exposure_retention: float,
                     initial=(6.0, 12.0), lower=(0.0, 0.0),
                     upper=(50.0, 100.0)) -> dict:
    """Fit depletion and arbitrary trigger exposure to days 3/28 BEC ratios."""
    def residuals(x):
        route = replace(Benralizumab(), be_depletion_delta=float(x[0]),
                        exposure_retention=exposure_retention,
                        trigger_exposure=float(x[1]))
        bec, _, _ = simulate_regimen(route, baseline_bec=baseline_bec,
                                     baseline_feno=40.0, last_day=28,
                                     dose_days=[0])
        return [bec[3] / bec[0] - day3_ratio,
                bec[28] / bec[0] - day28_ratio]
    result = least_squares(residuals, x0=initial, bounds=(lower, upper))
    return {"be_depletion_delta": float(result.x[0]),
            "trigger_exposure": float(result.x[1]),
            "exposure_retention": exposure_retention,
            "success": bool(result.success), "residuals": result.fun.copy()}


def fit_ics_feno(*, baseline_feno: float, day14_targets: Mapping[str, float],
                 exposure_retention: float, trigger_exposure: float,
                 target_day: int = 14) -> dict:
    """Separate category FeNO suppression fits with shared exposure kinetics."""
    output = {}
    for category, target_feno in day14_targets.items():
        def objective(delta):
            route = ICSFit(feno_drive_delta=float(delta),
                           exposure_retention=exposure_retention,
                           trigger_exposure=trigger_exposure)
            _, feno, _ = simulate_regimen(route, baseline_bec=400.0,
                                          baseline_feno=baseline_feno,
                                          last_day=target_day,
                                          dose_days=range(target_day))
            return feno[target_day] / feno[0] - target_feno / baseline_feno
        output[category] = float(brentq(objective, -0.999, 0.0))
    return output


def fit_ics_bec_categories(*, low_day56_ratio: float,
                           medium_untreated_ratio: float,
                           high_over_medium_ratio: float,
                           exposure_retention: float, trigger_exposure: float,
                           feno_deltas: Mapping[str, float],
                           baseline_bec: float = 400.0,
                           low_target_day: int = 56,
                           high_feno_policy: str = "medium_plateau") -> dict:
    """Low direct BEC fit; medium steady estimate; high cross-study product.

    The medium data are treated as near-steady, and high BEC is NOT a direct fit.
    The high/medium FeNO plateau is an explicit assumption.
    """
    if high_feno_policy != "medium_plateau":
        raise ValueError("Only evidence-constrained medium_plateau is implemented")
    base_release = Patient().be_marrow_release_baseline
    def objective(delta):
        route = ICSFit(be_marrow_release_delta=float(delta),
                       exposure_retention=exposure_retention,
                       trigger_exposure=trigger_exposure)
        bec, _, _ = simulate_regimen(route, baseline_bec=baseline_bec,
                                     baseline_feno=71., last_day=low_target_day,
                                     dose_days=range(low_target_day))
        return bec[low_target_day] / bec[0] - low_day56_ratio
    low = float(brentq(objective, -base_release + 1e-9, 0.0))
    activity = daily_steady_activity(exposure_retention, trigger_exposure)
    medium = steady_release_delta(medium_untreated_ratio, base_release, activity)
    high_ratio = medium_untreated_ratio * high_over_medium_ratio
    high = steady_release_delta(high_ratio, base_release, activity)
    params = {
        "low": {"be_marrow_release_delta": low, "feno_drive_delta": float(feno_deltas["low"])},
        "medium": {"be_marrow_release_delta": medium, "feno_drive_delta": float(feno_deltas["medium"])},
        "high": {"be_marrow_release_delta": high, "feno_drive_delta": float(feno_deltas["medium"])},
    }
    for p in params.values():
        p.update(exposure_retention=exposure_retention,
                 trigger_exposure=trigger_exposure)
    return {"categories": params, "steady_activity": activity,
            "high_ratio": high_ratio}


def fit_dupilumab(*, baseline_bec: float, baseline_feno: float,
                  week4_bec: float, week24_feno_ratio: float,
                  exposure_retention: float, trigger_exposure: float,
                  day4weeks: int = 28, day24weeks: int = 168) -> dict:
    """Fit FeNO inhibition and transient reduction in tissue recruitment."""
    def route_for(feno_delta=0.0, recruitment_delta=0.0):
        return replace(Dupilumab(), feno_drive_delta=float(feno_delta),
                       be_tissue_recruitment_delta=float(recruitment_delta),
                       exposure_retention=exposure_retention,
                       trigger_exposure=trigger_exposure)
    def dose_days(last_day):
        return [0, 0] + list(range(14, last_day, 14))
    def feno_obj(delta):
        _, feno, _ = simulate_regimen(route_for(feno_delta=delta),
                                      baseline_bec=baseline_bec, baseline_feno=baseline_feno,
                                      last_day=day24weeks, dose_days=dose_days(day24weeks))
        return feno[day24weeks] / feno[0] - week24_feno_ratio
    feno_delta = float(brentq(feno_obj, -0.999, 0.0))
    def bec_obj(delta):
        bec, _, _ = simulate_regimen(route_for(recruitment_delta=delta),
                                     baseline_bec=baseline_bec, baseline_feno=baseline_feno,
                                     last_day=day4weeks, dose_days=dose_days(day4weeks))
        return bec[day4weeks] / bec[0] - week4_bec / baseline_bec
    min_delta = -Patient().be_tissue_recruitment_baseline + 1e-6
    recruitment_delta = float(brentq(bec_obj, min_delta, 0.0))
    return {"be_tissue_recruitment_delta": recruitment_delta,
            "feno_drive_delta": feno_delta,
            "exposure_retention": exposure_retention,
            "trigger_exposure": trigger_exposure}


def fit_mepolizumab(*, baseline_bec: float, target_bec: float,
                    target_day: int, exposure_retention: float,
                    trigger_exposure: float, baseline_feno: float = 40.0,
                    dose_interval: int = 28) -> dict:
    """Fit one marrow-release delta to an add-on treatment BEC ratio."""
    def objective(delta):
        route = replace(Mepolizumab(), be_marrow_release_delta=float(delta),
                        exposure_retention=exposure_retention,
                        trigger_exposure=trigger_exposure)
        bec, _, _ = simulate_regimen(route, baseline_bec=baseline_bec,
                                     baseline_feno=baseline_feno, last_day=target_day,
                                     dose_days=range(0, target_day, dose_interval))
        return bec[target_day] / bec[0] - target_bec / baseline_bec
    lower = -Patient().be_marrow_release_baseline + 1e-9
    return {"be_marrow_release_delta": float(brentq(objective, lower, 0.0)),
            "exposure_retention": exposure_retention,
            "trigger_exposure": trigger_exposure}


def fit_depemokimab(*, baseline_bec: float, target_ratio: float,
                     target_day: int, exposure_retention: float,
                     trigger_exposure: float, baseline_feno: float = 40.0,
                     dose_interval: int = 182) -> dict:
    """Fit sustained BEC suppression to the SWIFT-1 week-52 target."""
    def objective(delta):
        route = replace(Depemokimab(), be_marrow_release_delta=float(delta),
                        exposure_retention=exposure_retention,
                        trigger_exposure=trigger_exposure)
        bec, _, _ = simulate_regimen(route, baseline_bec=baseline_bec,
                                     baseline_feno=baseline_feno, last_day=target_day,
                                     dose_days=range(0, target_day, dose_interval))
        return bec[target_day] / bec[0] - target_ratio
    lower = -Patient().be_marrow_release_baseline + 1e-9
    return {"be_marrow_release_delta": float(brentq(objective, lower, 0.0)),
            "exposure_retention": exposure_retention,
            "trigger_exposure": trigger_exposure}


def fit_tezepelumab(*, nav_bec: Mapping[int, float], nav_feno: Mapping[int, float],
                     exposure_retention: float, dose_interval: int = 28,
                     initial=(-.20, -.40, 3.0), trigger_bounds=(.01, 10.0)) -> dict:
    """Joint NAVIGATOR BEC/FeNO fit at all nonbaseline observation days."""
    days = sorted(set(nav_bec) | set(nav_feno))
    assert 0 in nav_bec and 0 in nav_feno
    last_day = max(days)
    def objective(x):
        route = replace(Tezepelumab(), be_marrow_release_delta=float(x[0]),
                        feno_drive_delta=float(x[1]),
                        exposure_retention=exposure_retention,
                        trigger_exposure=float(x[2]))
        bec, feno, _ = simulate_regimen(route, baseline_bec=nav_bec[0],
                                        baseline_feno=nav_feno[0], last_day=last_day,
                                        dose_days=range(0, last_day, dose_interval))
        return ([ (bec[d] - nav_bec[d]) / nav_bec[0] for d in nav_bec if d != 0 ]
                + [ (feno[d] - nav_feno[d]) / nav_feno[0] for d in nav_feno if d != 0 ])
    lower = -Patient().be_marrow_release_baseline + 1e-6
    result = least_squares(objective, x0=initial,
                           bounds=([lower, -.999, trigger_bounds[0]],
                                   [0., 0., trigger_bounds[1]]))
    return {"be_marrow_release_delta": float(result.x[0]),
            "feno_drive_delta": float(result.x[1]),
            "trigger_exposure": float(result.x[2]),
            "exposure_retention": exposure_retention,
            "success": bool(result.success), "residuals": result.fun.copy()}


def fit_ocs(*, day10_bec_ratio: float, day10_feno_ratio: float,
            reference_bec: float, reference_feno: float,
            course_days: int, exposure_retention: float,
            trigger_exposure: float, target_day: int | None = None) -> dict:
    """Fit reference OCS course using two independent single-route effects."""
    if target_day is None:
        target_day = course_days
    def route_for(marrow=0.0, feno=0.0):
        return replace(OCS(), be_marrow_release_delta=float(marrow),
                       feno_drive_delta=float(feno),
                       exposure_retention=exposure_retention,
                       trigger_exposure=trigger_exposure)
    def bec_obj(delta):
        bec, _, _ = simulate_regimen(route_for(marrow=delta),
                                     baseline_bec=reference_bec, baseline_feno=reference_feno,
                                     last_day=target_day,
                                     dose_days=range(course_days))
        return bec[target_day] / bec[0] - day10_bec_ratio
    def feno_obj(delta):
        _, feno, _ = simulate_regimen(route_for(feno=delta),
                                      baseline_bec=reference_bec, baseline_feno=reference_feno,
                                      last_day=target_day,
                                      dose_days=range(course_days))
        return feno[target_day] / feno[0] - day10_feno_ratio
    lower = -Patient().be_marrow_release_baseline + 1e-9
    marrow = float(brentq(bec_obj, lower, 0.0))
    feno = float(brentq(feno_obj, -.999, 0.0))
    return {"be_marrow_release_delta": marrow, "feno_drive_delta": feno,
            "exposure_retention": exposure_retention, "trigger_exposure": trigger_exposure}
