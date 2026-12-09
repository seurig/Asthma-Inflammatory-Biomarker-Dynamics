"""Treatment-history experiments built on the simulation and fitting APIs.

Scientific assumptions are supplied by the notebook. Historical simulation
aliases remain available for existing callers.
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from calculations import trigger_for_trough_activity
from fitting import fit_mepolizumab
from patient import Patient
from routes import ICS
from simulation import (
    steady_daily_activity,
    patient_from_stable_ics_baseline,
    RunInResult,
    simulate_ics_runin_and_addons,
    simulate_regimen,
)
from validation import cosmos_recovery_curves, withdrawal_error_metrics

__all__ = [
    "steady_daily_activity", "patient_from_stable_ics_baseline", "RunInResult",
    "simulate_ics_runin_and_addons", "CometProtocol", "reconstruct_comet",
    "common_asymptote_diagnostics", "calibration_equivalent_mepolizumab",
]


@dataclass(frozen=True)
class CometProtocol:
    """Explicit COMET reconstruction settings; time units are days."""
    runin_days: int
    prior_doses: int
    dose_interval: int
    followup_days: int
    ics_category: str
    reference_feno: float
    stop_historical_bec: float
    continue_historical_bec: float
    stop_randomization_bec: float
    continue_randomization_bec: float

    @property
    def prior_days(self):
        return self.prior_doses * self.dose_interval

    def arm_references(self, arm):
        if arm == 'stop':
            return self.stop_historical_bec, self.stop_randomization_bec
        if arm == 'continue':
            return self.continue_historical_bec, self.continue_randomization_bec
        raise ValueError(f'Unknown COMET arm: {arm}')


def _comet_arm(protocol, route, arm):
    """Return unaligned and aligned daily BEC states from randomization."""
    historical, baseline = protocol.arm_references(arm)
    prior = protocol.prior_days
    end = prior + protocol.followup_days
    dose_end = prior if arm == 'stop' else end + 1
    doses = {d: 1 for d in range(0, dose_end, protocol.dose_interval)}
    result = simulate_ics_runin_and_addons(
        [(historical, protocol.reference_feno)], ICS(dose_category=protocol.ics_category),
        [route], {'Mepolizumab': doses}, runin_days=protocol.runin_days,
        followup_days=end,
    )
    raw = result.addon_bec[prior:, 0]
    return raw, raw * (baseline / raw[0])


def reconstruct_comet(observations, *, protocol, nominal_route):
    """Regenerate both COMET arms; follow-up observations are not fitting inputs."""
    assert len(observations) == 26 and set(observations.arm) == {'stop', 'continue'}
    out = pd.DataFrame({'day': np.arange(protocol.followup_days + 1)})
    out['week'] = out.day / 7
    metrics, visits_all = [], []
    for arm in ('stop', 'continue'):
        raw, aligned = _comet_arm(protocol, nominal_route, arm)
        out[f'unscaled_model_{arm}'] = raw
        out[f'model_{arm}'] = aligned
        visits = observations[observations.arm == arm].copy().sort_values('day')
        np.testing.assert_array_equal(visits.day, np.arange(28, 365, 28))
        pred = out.set_index('day').loc[visits.day, f'model_{arm}'].to_numpy()
        raw_visit = out.set_index('day').loc[visits.day, f'unscaled_model_{arm}'].to_numpy()
        visits['model_BEC_cells_uL'] = pred
        visits['model_BEC_unaligned_cells_uL'] = raw_visit
        visits_all.append(visits)
        for window, mask in [('weeks4_to_12', visits.week.le(12).to_numpy()),
                             ('weeks4_to_52', np.ones(len(visits), dtype=bool))]:
            err = (pred - visits.published_LS_mean_BEC_cells_uL.to_numpy())[mask]
            metrics.append(dict(arm=arm, window=window, n=len(err),
                                MAE_cells_uL=np.mean(abs(err)), RMSE_cells_uL=np.sqrt(np.mean(err**2))))
    return out, pd.DataFrame(metrics), pd.concat(visits_all, ignore_index=True)


def common_asymptote_diagnostics(daily, observations, *, protocol, half_life_days,
                                 cosmos_early_bec, cosmos_late_bec, cosmos_early_day,
                                 cosmos_late_day):
    """Compare nominal curves, fixed-shape rescaling and re-anchored COSMOS timing."""
    days = daily.day.to_numpy()
    y = daily.model_stop.to_numpy()
    b0, historical = protocol.stop_randomization_bec, protocol.stop_historical_bec
    native = historical * b0 / daily.unscaled_model_stop.iloc[0]

    def references(asymptote):
        return cosmos_recovery_curves(
            days, baseline_bec=b0, asymptote=asymptote, half_life_days=half_life_days,
            cosmos_early_bec=cosmos_early_bec, cosmos_late_bec=cosmos_late_bec,
            cosmos_early_day=cosmos_early_day, cosmos_late_day=cosmos_late_day,
            days_since_last_dose=protocol.dose_interval,
        )

    nominal = {'simulator': y, **references(historical)}
    curves = pd.DataFrame({'day': days})
    metrics = []
    for name, curve in nominal.items():
        curves[f'nominal_{name}'] = curve
        metrics.extend(withdrawal_error_metrics(curve, observations, group='nominal', model=name))
    # Historical export label common_300 refers to the COMET historical reference.
    for asym, label in [(historical, 'common_300'), (native, 'common_native')]:
        for name, curve in nominal.items():
            old = native if name == 'simulator' else historical
            z = b0 + (curve - b0) * (asym - b0) / (old - b0)
            curves[f'{label}_{name}'] = z
            metrics.extend(withdrawal_error_metrics(z, observations, group=label, model=name, asymptote=asym))
        for name, z in references(asym).items():
            if name == 'immediate':
                continue
            curves[f'{label}_reanchored_{name}'] = z
            metrics.extend(withdrawal_error_metrics(z, observations, group=label+'_reanchored', model=name, asymptote=asym))
    return curves, pd.DataFrame(metrics)


def calibration_equivalent_mepolizumab(daily, observations, *, protocol, nominal_route,
                                       trough_grid, nominal_trough, half_life_days,
                                       calibration_baseline_bec, calibration_target_bec,
                                       calibration_target_day, calibration_reference_feno):
    """Refit only marrow release for each feasible exposure convention.

    COMET follow-up is used for descriptive evaluation, not fitting or selection.
    The original nominal route is not modified.
    """
    nom = nominal_route
    days = daily.day.to_numpy()
    b0, historical = protocol.stop_randomization_bec, protocol.stop_historical_bec
    native = historical * b0 / daily.unscaled_model_stop.iloc[0]
    target = calibration_target_bec / calibration_baseline_bec
    interval = protocol.dose_interval
    np.testing.assert_allclose(nom.exposure_retention, 2**(-1/half_life_days), atol=1e-12, rtol=0)
    # Preserve the integer representation of the archived 19-day metadata.
    recorded_half_life = int(half_life_days) if float(half_life_days).is_integer() else half_life_days
    rows, metrics = [], []
    trajectories = pd.DataFrame({'day': days})
    for activity in trough_grid:
        trigger = trigger_for_trough_activity(activity, nom.exposure_retention, interval)
        row = dict(trough_convention=activity, trigger_exposure=trigger,
                   retention=nom.exposure_retention, half_life_days=recorded_half_life, target_ratio=target)
        low = -Patient().be_marrow_release_baseline + 1e-9

        def ratio(delta):
            route = replace(nom, trigger_exposure=trigger, be_marrow_release_delta=delta)
            b, _, _ = simulate_regimen(route, baseline_bec=calibration_baseline_bec,
                                      baseline_feno=calibration_reference_feno,
                                      last_day=calibration_target_day,
                                      dose_days=range(0, calibration_target_day, interval))
            return b[-1] / b[0]

        row['minimum_achievable_ratio'] = ratio(low)
        if row['minimum_achievable_ratio'] > target:
            row.update(status='infeasible')
            rows.append(row)
            continue
        fit = fit_mepolizumab(baseline_bec=calibration_baseline_bec, target_bec=calibration_target_bec,
                              target_day=calibration_target_day, exposure_retention=nom.exposure_retention,
                              trigger_exposure=trigger, baseline_feno=calibration_reference_feno,
                              dose_interval=interval)
        route = replace(nom, **fit)
        cal = ratio(route.be_marrow_release_delta)
        assert abs(cal - target) < 1e-9
        raw, _ = _comet_arm(protocol, route, 'stop')
        # Preserve the original diagnostic's arithmetic order.
        z = raw * b0 / raw[0]
        asym = historical * b0 / raw[0]
        shape = b0 + (z - b0) * (native - b0) / (asym - b0)
        row.update(status='feasible', marrow_delta=route.be_marrow_release_delta,
                   achieved_ratio=cal, calibration_residual=cal-target,
                   raw_randomization_BEC=raw[0], aligned_asymptote=asym,
                   week4=z[28], week8=z[56], week12=z[84], week52=z[364])
        rows.append(row)
        trajectories[f'trough_{activity:.2f}'] = z
        trajectories[f'shape_common_{activity:.2f}'] = shape
        metrics.extend(withdrawal_error_metrics(z, observations, group='trough', model=f'{activity:.2f}', asymptote=asym))
        metrics.extend(withdrawal_error_metrics(shape, observations, group='trough_shape_common', model=f'{activity:.2f}', asymptote=native))
        if activity == nominal_trough:
            np.testing.assert_allclose(z, daily.model_stop.to_numpy(), atol=1e-9, rtol=0)
            assert abs(route.be_marrow_release_delta - nom.be_marrow_release_delta) < 1e-10
    return pd.DataFrame(rows), trajectories, pd.DataFrame(metrics)
