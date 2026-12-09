from dataclasses import dataclass
from typing import Mapping, Sequence
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from routes import RouteEffect
from patient import Cohort, Patient

def calculate_next_bec(marrow_release_rate: float, loss_rate: float, bec_untreated_equilibrium: float, cur_bec: float) -> float:
  ''' Calculates next BEC after one day using dB/dt = P - kB.'''
  marrow_release_flux = bec_untreated_equilibrium * marrow_release_rate

  if loss_rate == 0:
    return cur_bec + marrow_release_flux

  survival = np.exp(-loss_rate)
  return cur_bec * survival + (marrow_release_flux / loss_rate) * (1 - survival)

def calculate_next_feno(feno_target: float, feno_response_rate: float, cur_feno: float) -> float:
    """Calculate FeNO after one day."""
    return feno_target + (cur_feno - feno_target) * np.exp(-feno_response_rate)


def combine_process_rate(baseline: float, effects, label: str = "process") -> float:
    """Combine route effects by multiplying remaining-process fractions.

    effects contains tuples:
        (delta_at_full_activity, current_activity, route_name)

    Single-route behavior is identical to the original additive model.
    Multiplicative combination is a modeling assumption.
    """
    if baseline < 0 or not np.isfinite(baseline):
        raise ValueError(f"{label}: baseline must be finite and nonnegative")

    effects = list(effects)

    if baseline == 0:
        if any(delta < 0 for delta, _activity, _name in effects):
            raise ValueError(f"{label}: cannot suppress a zero baseline")

        return float(
            sum(delta * activity for delta, activity, _name in effects)
        )

    result = float(baseline)

    for delta, activity, name in effects:
        if not np.isfinite(delta) or not np.isfinite(activity):
            raise ValueError(
                f"{label}/{name}: nonfinite parameter or activity"
            )

        if activity < -1e-12 or activity > 1 + 1e-12:
            raise ValueError(
                f"{label}/{name}: activity outside [0, 1]"
            )

        if delta < -baseline - 1e-12:
            raise ValueError(
                f"{label}/{name}: suppressive delta {delta:g} "
                f"exceeds baseline {baseline:g}; refit/redefine that route"
            )

        factor = 1.0 + (delta / baseline) * activity
        result *= max(0.0, factor)

    return result


def TimeStep(
    cohort: Cohort,
    route_effect_list: list[RouteEffect],
    triggered_routes: list[str] | None = None
) -> None:
    """Move the simulation forward one day with bounded route effects."""

    if triggered_routes is None:
        triggered_routes = []

    route_effect_dict = {
        type(route_effect).__name__: route_effect
        for route_effect in route_effect_list
    }

    for patient in cohort.patients:

        # Reset the previously calculated effective route deltas
        patient.reset_route_deltas()

        # ----------------------------------------------------
        # 1. Update exposure and activity for every route
        # ----------------------------------------------------

        for route_key, previous_exposure in patient.route_exposures.items():

            route_effect = route_effect_dict[route_key]

            if not 0 <= route_effect.exposure_retention <= 1:
                raise ValueError(
                    f"{route_key}: exposure_retention must be in [0, 1]"
                )

            if route_effect.trigger_exposure < 0:
                raise ValueError(
                    f"{route_key}: trigger_exposure must be nonnegative"
                )

            current_exposure = (
                previous_exposure * route_effect.exposure_retention
                + triggered_routes.count(route_key)
                * route_effect.trigger_exposure
            )

            patient.route_exposures[route_key] = current_exposure

            # Equivalent to 1 - exp(-exposure), but more stable
            patient.route_activities[route_key] = -np.expm1(
                -current_exposure
            )

        # ----------------------------------------------------
        # 2. Collect effects on a given physiological process
        # ----------------------------------------------------

        def effects(attribute):
            return [
                (
                    getattr(route, attribute),
                    patient.route_activities[type(route).__name__],
                    type(route).__name__
                )
                for route in route_effect_list
            ]

        # ----------------------------------------------------
        # 3. Combine shared-process effects multiplicatively
        # ----------------------------------------------------

        release = combine_process_rate(
            patient.be_marrow_release_baseline,
            effects("be_marrow_release_delta"),
            "marrow release"
        )

        recruitment = combine_process_rate(
            patient.be_tissue_recruitment_baseline,
            effects("be_tissue_recruitment_delta"),
            "tissue recruitment"
        )

        feno_drive = combine_process_rate(
            1.0,
            effects("feno_drive_delta"),
            "FeNO drive"
        )

        # ----------------------------------------------------
        # 4. Direct eosinophil depletion remains additive
        # ----------------------------------------------------

        depletion = sum(
            route.be_depletion_delta
            * patient.route_activities[type(route).__name__]
            for route in route_effect_list
        )

        if patient.be_death_baseline < 0 or any(
            route.be_depletion_delta < 0
            for route in route_effect_list
        ):
            raise ValueError(
                "Natural death and route depletion must be nonnegative"
            )

        # ----------------------------------------------------
        # 5. Store effective changes for Patient/Cohort output
        # ----------------------------------------------------

        patient.be_marrow_release_delta = (
            release - patient.be_marrow_release_baseline
        )

        patient.be_tissue_recruitment_delta = (
            recruitment - patient.be_tissue_recruitment_baseline
        )

        patient.be_depletion_delta = depletion

        patient.feno_drive_delta = feno_drive - 1.0

        # ----------------------------------------------------
        # 6. Compute final physiological rates
        # ----------------------------------------------------

        loss_rate = (
            recruitment
            + patient.be_death_baseline
            + depletion
        )

        feno_target = (
            patient.feno_untreated_equilibrium
            * feno_drive
        )

        # ----------------------------------------------------
        # 7. Update biomarkers using existing equations
        # ----------------------------------------------------

        patient.cur_bec = calculate_next_bec(
            release,
            loss_rate,
            patient.bec_untreated_equilibrium,
            patient.cur_bec
        )

        patient.cur_feno = calculate_next_feno(
            feno_target,
            patient.feno_response_rate,
            patient.cur_feno
        )

@dataclass
class ModelSimulator():
  route_effect_list: list[RouteEffect]
  timeframe: int = 90

  def reset_history(self):
    self.bec_history, self.feno_history, self.release_history, self.tissue_history, self.death_history, self.route_depletion_history = [], [], [], [], [], []

  def __post_init__(self):
    self.reset_history()
    self.treatment_history = [[] for _ in range(self.timeframe)]    
    
  def simulate(self, patients, progress_bar=False):
    self.reset_history()

    route_names = [
        type(route_effect).__name__
        for route_effect in self.route_effect_list
    ]

    for patient in patients:
      patient.init_routes(route_names)

    self.cohort = Cohort(patients=patients)
    for treatment in tqdm(self.treatment_history, disable=not progress_bar):
      self.bec_history.append(self.cohort.becs)
      self.feno_history.append(self.cohort.fenos)
      self.release_history.append(self.cohort.be_marrow_release_rates)
      self.tissue_history.append(self.cohort.be_tissue_recruitment_rates)
      self.death_history.append(self.cohort.be_natural_death_rates)
      self.route_depletion_history.append(self.cohort.be_route_depletion_rates)

      TimeStep(self.cohort, route_effect_list=self.route_effect_list, triggered_routes=treatment)

  def save_simulation(self, path="simulation_history.csv"):
    
    records = []

    for day, (becs, fenos, releases, tissues, deaths, depletions) in enumerate(
        zip(
            self.bec_history,
            self.feno_history,
            self.release_history,
            self.tissue_history,
            self.death_history,
            self.route_depletion_history
        )
    ):
        for patient_idx, (bec, feno, release, tissue, death, depletion) in enumerate(
            zip(becs, fenos, releases, tissues, deaths, depletions)
        ):
            records.append({
                "day": day,
                "patient": patient_idx,
                "bec": float(bec),
                "feno": float(feno),
                "be_marrow_release_rate": float(release),
                "be_tissue_recruitment_rate": float(tissue),
                "be_natural_death_rate": float(death),
                "be_route_depletion_rate": float(depletion),
            })

    simulation_df = pd.DataFrame(records)

    simulation_df.to_csv(
        path,
        index=False
    )

  def plot_simulation(self):
  
    fig, ax = plt.subplots(1, 3, figsize=(25,5))
    ax.flatten()

    ax[0].plot(list(range(self.timeframe)), self.bec_history)

    ax[1].plot(list(range(self.timeframe)), self.release_history)
    ax[1].plot(list(range(self.timeframe)), self.tissue_history)
    ax[1].plot(list(range(self.timeframe)), self.death_history)
    ax[1].plot(list(range(self.timeframe)), self.route_depletion_history)
    ax[1].legend(["Release", "Recruitment", "Natural Death", "Route Depletion"])
  
    ax[2].plot(list(range(self.timeframe)), self.feno_history)

    plt.show()
    plt.close()


# ============================================================
# Scenario helpers 
# ============================================================
def steady_daily_activity(route: RouteEffect, daily_triggers: int = 1) -> float:
    """Steady post-dose activity under repeated identical daily triggers."""
    if int(daily_triggers) != daily_triggers or daily_triggers < 1:
        raise ValueError("daily_triggers must be a positive integer")
    if not (0 <= route.exposure_retention < 1):
        raise ValueError("Steady exposure requires 0 <= exposure_retention < 1")
    if route.trigger_exposure <= 0:
        raise ValueError("trigger_exposure must be positive")
    exposure = daily_triggers * route.trigger_exposure / (1 - route.exposure_retention)
    return float(-np.expm1(-exposure))


def patient_from_stable_ics_baseline(
    observed_bec: float,
    observed_feno: float,
    ics_route: RouteEffect,
    daily_ics_triggers: int = 1,
    **patient_parameters
) -> Patient:
    """Construct an assumed *untreated* reference matching an ICS-treated target.

    Parameters observed_bec/feno are representative values *under stable ICS*.
    We invert the exact steady-state equations for the specified ICS regimen.
    This is not a unique biological inference; the untreated values are
    conditional on assumed patient kinetics, route parameters and ICS dose.
    """
    if observed_bec <= 0 or observed_feno <= 0:
        raise ValueError("ICS-treated biomarker reference values must be positive")

    base = Patient(**patient_parameters)
    activity = steady_daily_activity(ics_route, daily_ics_triggers)
    name = type(ics_route).__name__

    def single_rate(baseline, delta, label):
        return combine_process_rate(baseline, [(delta, activity, name)], label)

    release = single_rate(
        base.be_marrow_release_baseline,
        ics_route.be_marrow_release_delta,
        "marrow release"
    )
    recruitment = single_rate(
        base.be_tissue_recruitment_baseline,
        ics_route.be_tissue_recruitment_delta,
        "tissue recruitment"
    )
    depletion = ics_route.be_depletion_delta * activity
    if depletion < 0:
        raise ValueError("ICS route depletion must be nonnegative")
    loss = recruitment + base.be_death_baseline + depletion
    drive = single_rate(1.0, ics_route.feno_drive_delta, "FeNO drive")

    if release <= 0 or drive <= 0 or loss <= 0:
        raise ValueError("ICS equilibrium cannot be inverted with zero release/drive/loss")

    # dBEC/dt = untreated_BEC*release - loss*BEC
    untreated_bec = observed_bec * loss / release
    # FeNO* = untreated_FeNO * drug-modified drive
    untreated_feno = observed_feno / drive

    base.bec_untreated_equilibrium = float(untreated_bec)
    base.feno_untreated_equilibrium = float(untreated_feno)
    # Start the run-in at the assumed untreated equilibrium, no drug active.
    base.cur_bec = float(untreated_bec)
    base.cur_feno = float(untreated_feno)
    return base


@dataclass
class RunInResult:
    simulator: ModelSimulator
    patients: list[Patient]
    relative_days: np.ndarray
    bec: np.ndarray               # [day index, patient index]
    feno: np.ndarray              # [day index, patient index]
    ics_reference_bec: np.ndarray
    ics_reference_feno: np.ndarray
    runin_days: int

    @property
    def addon_bec(self) -> np.ndarray:
        return self.bec[self.runin_days:]

    @property
    def addon_feno(self) -> np.ndarray:
        return self.feno[self.runin_days:]


def simulate_ics_runin_and_addons(
    observed_ics_baselines: Sequence[tuple[float, float]],
    ics_route: RouteEffect,
    addon_routes: Sequence[RouteEffect],
    addon_schedule: Mapping[str, Mapping[int, int]],
    *,
    runin_days: int = 56,
    followup_days: int = 364,
    daily_ics_triggers: int = 1,
    patient_parameters: Sequence[dict] | None = None,
    convergence_tolerance: float = 1e-3,
) -> RunInResult:
    """Run ICS daily, then introduce one or more add-on routes.

    addon_schedule maps class names to {relative_day: number_of_doses}.
    Relative day 0 is the first day AFTER the ICS run-in; doses on that
    day affect recorded biomarker states starting on relative day 1.

    Example: {"Mepolizumab": {0: 1, 28: 1, 56: 1}}
             {"Dupilumab": {0: 2, 14: 1, 28: 1}} (loading dose)

    The single uninterrupted timeline preserves the ICS exposure state.
    Every individual's BEC and FeNO must be close to the observed ICS
    reference at add-on day 0. Increase runin_days if not converged.
    """
    if not isinstance(runin_days, int) or runin_days < 1:
        raise ValueError("runin_days must be a positive integer")
    if not isinstance(followup_days, int) or followup_days < 1:
        raise ValueError("followup_days must be a positive integer")
    if not observed_ics_baselines:
        raise ValueError("At least one observed ICS-treated baseline is required")

    addon_routes = list(addon_routes)
    route_list = [ics_route] + addon_routes
    route_names = [type(route).__name__ for route in route_list]
    if len(set(route_names)) != len(route_names):
        raise ValueError("Each route class may appear only once")

    allowed_addon_names = set(route_names[1:])
    if set(addon_schedule) - allowed_addon_names:
        raise ValueError("Schedule references a route not in addon_routes")

    if patient_parameters is None:
        patient_parameters = [{} for _ in observed_ics_baselines]
    if len(patient_parameters) != len(observed_ics_baselines):
        raise ValueError("patient_parameters must match the baseline count")

    patients = [
        patient_from_stable_ics_baseline(
            bec, feno, ics_route,
            daily_ics_triggers=daily_ics_triggers,
            **params,
        )
        for (bec, feno), params in zip(observed_ics_baselines, patient_parameters)
    ]

    # States at day runin_days are recorded before the first add-on trigger.
    timeframe = runin_days + followup_days + 1
    simulator = ModelSimulator(route_effect_list=route_list, timeframe=timeframe)

    for absolute_day in range(timeframe):
        triggers = [type(ics_route).__name__] * daily_ics_triggers
        relative_day = absolute_day - runin_days
        if 0 <= relative_day <= followup_days:
            for name in route_names[1:]:
                dose_count = addon_schedule.get(name, {}).get(relative_day, 0)
                if not isinstance(dose_count, int) or dose_count < 0:
                    raise ValueError(f"Invalid dose count for {name} day {relative_day}")
                triggers.extend([name] * dose_count)
        simulator.treatment_history[absolute_day] = triggers

    simulator.simulate(patients=patients)
    bec = np.array(simulator.bec_history, dtype=float)
    feno = np.array(simulator.feno_history, dtype=float)
    target_bec = np.array([b for b, _f in observed_ics_baselines])
    target_feno = np.array([f for _b, f in observed_ics_baselines])

    # Test every patient, not just the cohort average.
    bec_error = np.abs(bec[runin_days] - target_bec) / np.maximum(target_bec, 1.0)
    feno_error = np.abs(feno[runin_days] - target_feno) / np.maximum(target_feno, 1.0)
    # Also require negligible day-to-day drift of each patient's biomarkers.
    bec_drift = np.abs(bec[runin_days] - bec[runin_days-1]) / np.maximum(target_bec, 1.0)
    feno_drift = np.abs(feno[runin_days] - feno[runin_days-1]) / np.maximum(target_feno, 1.0)
    worst_error = float(np.max(np.r_[bec_error, feno_error, bec_drift, feno_drift]))
    if worst_error > convergence_tolerance:
        raise ValueError(
            f"ICS run-in has not stabilized to its reference: "
            f"worst relative discrepancy={worst_error:.3%}; "
            "increase runin_days or revisit assumptions"
        )

    return RunInResult(
        simulator=simulator,
        patients=patients,
        relative_days=np.arange(-runin_days, followup_days + 1),
        bec=bec,
        feno=feno,
        ics_reference_bec=target_bec,
        ics_reference_feno=target_feno,
        runin_days=runin_days,
    )


def simulate_regimen(
    route: RouteEffect,
    *,
    baseline_bec: float,
    baseline_feno: float,
    last_day: int,
    dose_days,
) -> tuple[np.ndarray, np.ndarray, ModelSimulator]:
    """Simulate a single named route, including repeated same-day triggers.

    A dose on day d modifies the recorded state beginning on day d+1.
    Study baseline is assumed already at equilibrium under unchanged controllers.
    """
    if not isinstance(last_day, int) or last_day < 0:
        raise ValueError("last_day must be a nonnegative integer")
    patient = Patient(
        bec_untreated_equilibrium=float(baseline_bec),
        cur_bec=float(baseline_bec),
        feno_untreated_equilibrium=float(baseline_feno),
        cur_feno=float(baseline_feno),
    )
    sim = ModelSimulator(route_effect_list=[route], timeframe=last_day + 1)
    name = type(route).__name__
    for day in dose_days:
        if 0 <= day < last_day:
            sim.treatment_history[day].append(name)
    sim.simulate(patients=[patient])
    bec = np.array([v[0] for v in sim.bec_history], dtype=float)
    feno = np.array([v[0] for v in sim.feno_history], dtype=float)
    return bec, feno, sim
