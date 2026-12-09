"""Deterministic one-at-a-time sensitivity analysis for the airway-inflammation model.

Uses the unchanged patient.py, routes.py, simulation.py, experiments.py modules.

Each nonzero model parameter is varied separately, with everything else fixed.
Bounds are chosen using this hierarchy:
  1. Complete, reviewed candidate ranges from the project's literature audit,
     provided the range applies to this exact scenario/parameter.
     OCS clinical-response bounds are freshly inverted in the ICS-background
     reference experiment, with the original reference coefficients unchanged.
  2. Otherwise, a mathematical +/-10% perturbation of the signed coefficient
     (or the equivalent exposure decay rate, NOT the retention fraction).
  3. Infeasible bounds are omitted, never clipped or refitted. Each excluded
     perturbation is logged and shown as invalid in the CSV; the figures
     clearly annotate any remaining one-sided band.

Literature-supported ranges are not all statistical confidence intervals:
  A = published PK coefficient CI translated to a simplified model rate;
  B = cross-dose / cross-study plausible kinetic ranges;
  C = conditionally inverted clinical-response intervals under fixed assumptions.

A sensitivity band is the pointwise envelope of valid reference/perturbed
simulations, NOT a confidence interval. Treatment-specific tornado time points
are used; parameters below a declared small effect threshold are omitted ONLY
from the tornado figures, not the underlying CSV result tables. A/B/C and exploratory mathematical
perturbations are distinguished in exports and plots. No patient heterogeneity,
new mechanisms, recalibration, or probabilistic sampling is performed.

For ICS add-on experiments, observed BEC/FeNO under stable ICS are held fixed.
The conditional unobserved untreated equilibrium is recomputed under each
perturbation, as in experiments.py. This must not be interpreted as uniquely
identifying pretreatment biology.

Sources/derivation caveats are transcribed from the audited candidate register;
no claim of independent verification is made by this module. The experimental
schedules are illustrative, not exact reproductions of source trials.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from math import exp, isfinite, log
from typing import Mapping, Sequence

from scipy.optimize import brentq
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import simulate_ics_runin_and_addons
from patient import Patient
from routes import (
    Benralizumab, Depemokimab, Dupilumab, ICS, Mepolizumab,
    OCS, RouteEffect, Tezepelumab,
)
from simulation import ModelSimulator


# Default numerical sensitivity range (relative to a *parameter value*).
DEFAULT_FRACTION = 0.10
# Difference in percent-of-starting-biomarker percentage points.
# Only affects visibility in tornado plots; not the simulation/CSV results.
DEFAULT_TORNADO_MIN_EFFECT_PP = 0.01
_ROUTE_EFFECT_FIELDS = (
    "be_marrow_release_delta",
    "be_tissue_recruitment_delta",
    "be_depletion_delta",
    "feno_drive_delta",
)


@dataclass(frozen=True)
class Scenario:
    """Fixed reference scenario; values and regimens are illustrative.

    For ics_addon, baseline_bec/feno are OBSERVED under stable background ICS.
    For untreated_start, they are the untreated starting equilibrium.
    """

    name: str
    mode: str                         # 'untreated_start' or 'ics_addon'
    baseline_bec: float               # cells/uL
    baseline_feno: float              # ppb
    followup_days: int               # last recorded relative day
    routes: tuple[RouteEffect, ...]   # treatments to start/perturb
    doses: Mapping[str, Mapping[int, int]]
    background_ics: ICS | None = None
    ics_runin_days: int = 112
    patient_parameters: Mapping[str, float] = field(default_factory=dict)
    evaluation_days: tuple[int, ...] = (28,)
    # Biomarker-specific primary tornado day. Omit an outcome when no tornado
    # is scientifically informative (e.g. BEC-only anti-IL-5 route and FeNO).
    # None means custom scenarios default to their last evaluation day for both.
    tornado_days: Mapping[str, int] | None = None
    bounds_group: str | None = None  # matching audited scenario; None disables context-specific bounds


@dataclass(frozen=True)
class ParameterSpec:
    owner: str          # 'patient' or route class name
    name: str           # physiological or route parameter name
    nominal: float

    @property
    def key(self) -> str:
        return f"{self.owner}.{self.name}"


@dataclass
class Trajectory:
    day: np.ndarray
    bec: np.ndarray
    feno: np.ndarray

    def measure(self, biomarker: str) -> np.ndarray:
        key = biomarker.strip().lower()
        if key == "bec":
            return self.bec
        if key == "feno":
            return self.feno
        raise ValueError("biomarker must be 'BEC' or 'FeNO'")


@dataclass(frozen=True)
class BoundSelection:
    lower: float
    upper: float
    method: str          # 'literature-informed' or 'exploratory mathematical ±10%'
    evidence: str        # A, B, C, or M
    source: str          # human-readable origin
    source_url: str
    interpretation: str


# Reviewed COMPLETE ranges from airway_sensitivity_bounds_candidates.csv.
# Direct and indirect sources must not be interpreted as interchangeable CIs.
# Context-specific response-derived (C) bounds apply only to the named
# calibration scenario, not to an arbitrary patient or alternate regimen.
# Medium-ICS FeNO's incomplete interval is deliberately not included.
_LITERATURE_BOUNDS: dict[tuple[str, str], BoundSelection] = {
    ("all", "patient.feno_response_rate"): BoundSelection(
        0.1459257222231463, 0.3696784962986374,
        "literature-informed", "B", "FENOtype 2012",
        "https://pubmed.ncbi.nlm.nih.gov/23364390/",
        "Union of published ICS dose-group 95% half-life intervals; extrapolated to other drugs, not universal physiological CI."),
    ("Benralizumab", "Benralizumab.exposure_decay_rate"): BoundSelection(
        0.0385081766977747, 0.0478032538317203,
        "literature-informed", "B", "Yan et al. 2019",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC6584252/",
        "Between-study PK half-life estimates; effective first-order exposure approximation."),
    ("Mepolizumab", "Mepolizumab.exposure_decay_rate"): BoundSelection(
        0.031506690025452, 0.0433216987849965,
        "literature-informed", "B", "Nucala product information",
        "https://www.medicines.org.uk/emc/product/1938/smpc",
        "Published 16–22 day SC terminal half-life range, mapped to simplified exposure decay."),
    ("Depemokimab", "Depemokimab.exposure_decay_rate"): BoundSelection(
        0.0130782486898102, 0.0182407152778932,
        "literature-informed", "B", "Exdensur EMA product information 2026",
        "https://www.ema.europa.eu/en/documents/product-information/exdensur-epar-product-information_en.pdf",
        "Published 38–53 day PK half-life range; different populations/study conditions."),
    ("Dupilumab", "Dupilumab.exposure_decay_rate"): BoundSelection(
        0.0395, 0.0442,
        "literature-informed", "A", "Zhang et al. 2021 PopPK",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC8376131/",
        "Published 95% CI for linear elimination coefficient, NOT full nonlinear dupilumab PK."),
    ("Tezepelumab", "Tezepelumab.exposure_decay_rate"): BoundSelection(
        0.0266592200958776, 0.0348315166110525,
        "literature-informed", "B", "Early phase I; asthma PopPK",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC6766783/",
        "Optional broader cross-population half-life stress range; reference already at lower boundary."),
    ("ICS low", "ICS.be_marrow_release_delta"): BoundSelection(
        -0.2491804961956388, -0.03784283236616,
        "literature-informed", "C", "Melhorn et al. 2023 ICS n=11",
        "https://thorax.bmj.com/content/78/Suppl_4/A205",
        "Conditional inversion of published BEC reduction interval in a specified reference scenario; across cohorts/regimens."),
    ("ICS low", "ICS.feno_drive_delta"): BoundSelection(
        -0.9295970668571764, -0.6861311683945827,
        "literature-informed", "C", "FENOtype fluticasone FP100",
        "https://pubmed.ncbi.nlm.nih.gov/23364390/",
        "Conditional inversion of CI on treated mean FeNO, baseline held at its published mean."),
    ("ICS medium", "ICS.be_marrow_release_delta"): BoundSelection(
        -0.2674961123595516, -0.1101454580304036,
        "literature-informed", "C", "Anderson et al. 2017",
        "https://pubmed.ncbi.nlm.nih.gov/28065396/",
        "Conditional inversion of treated mean BEC CI with untreated mean held fixed."),
    # OCS bounds are NOT static: see recalculate_ocs_ics_bounds() below.

}

# Melhorn et al. (2023) earlier OCS cohort: reported reduction 95% confidence
# intervals. These are endpoint uncertainty limits, NOT coefficient CIs.
# They are transferred conditionally to the illustrative 10-day OCS-on-ICS
# scenario, where the model coefficients are re-inverted explicitly.
OCS_CLINICAL_REDUCTION_LIMITS = {
    "BEC": (0.643, 0.923),
    "FeNO": (0.180, 0.515),
}
OCS_CLINICAL_SOURCE = "Melhorn et al. 2023 OCS cohort (n=13)"
OCS_CLINICAL_SOURCE_URL = "https://thorax.bmj.com/content/78/Suppl_4/A205"


def recalculate_ocs_ics_bounds(scenario: Scenario, parameter_key: str) -> BoundSelection:
    """Invert published OCS response limits using this EXACT stable-ICS scenario.

    This is a separate, conditional parameter-bound calculation; it does not
    re-fit or change the model's nominal OCS parameters, ICS, or physiological
    coefficients during sensitivity analysis.

    Targets: fractional change from day 0 to day 10 during an uninterrupted
    10-day course (days 0-9), with the prescribed preexisting ICS run-in.
    """
    if scenario.mode != "ics_addon" or scenario.background_ics is None:
        raise ValueError("OCS bound recalculation requires an ICS add-on experiment")
    if len(scenario.routes) != 1 or not isinstance(scenario.routes[0], OCS):
        raise ValueError("OCS bound recalculation requires exactly one OCS add-on route")
    if scenario.followup_days < 10:
        raise ValueError("OCS experiment must include day 10")
    if dict(scenario.doses.get("OCS", {})) != {d: 1 for d in range(10)}:
        raise ValueError("OCS clinical intervals apply only to the 10-day course")
    if parameter_key == "OCS.be_marrow_release_delta":
        outcome, variable = "BEC", "be_marrow_release_delta"
        low_allowed = -_reference_patient(scenario).be_marrow_release_baseline + 1e-9
    elif parameter_key == "OCS.feno_drive_delta":
        outcome, variable = "FeNO", "feno_drive_delta"
        low_allowed = -1 + 1e-9
    else:
        raise ValueError(f"Not an OCS clinical-response parameter: {parameter_key}")

    nominal = float(getattr(scenario.routes[0], variable))
    spec = ParameterSpec("OCS", variable, nominal)
    reduction_low, reduction_high = OCS_CLINICAL_REDUCTION_LIMITS[outcome]

    def model_reduction(coefficient: float) -> float:
        altered = _with_parameter_value(scenario, spec, coefficient)
        trajectory = run_scenario(altered)
        y = trajectory.measure(outcome)
        return 1.0 - float(y[10] / y[0])

    # More negative coefficients mean stronger biomarker suppression.
    # If targets are outside the feasible interval, do NOT clip or invent bounds.
    max_reduction = model_reduction(low_allowed)
    min_reduction = model_reduction(0.0)
    tol = 1e-7
    if not (min_reduction - tol <= reduction_low <= reduction_high <= max_reduction + tol):
        raise ValueError(
            f"OCS {outcome} clinical limits [{reduction_low:g}, {reduction_high:g}] "
            f"are not both reachable with this scenario; reachable reductions "
            f"[{min_reduction:g}, {max_reduction:g}]"
        )

    def invert(target: float) -> float:
        coefficient = float(brentq(
            lambda x: model_reduction(x) - target,
            low_allowed, 0.0, xtol=1e-12, rtol=1e-12,
        ))
        if abs(model_reduction(coefficient) - target) > 1e-6:
            raise ValueError("OCS endpoint inversion did not reproduce its target")
        return coefficient

    lower_bound = invert(reduction_high)  # stronger inhibition
    upper_bound = invert(reduction_low)   # weaker inhibition
    if not (lower_bound <= nominal <= upper_bound):
        raise ValueError("OCS reference coefficient lies outside response-derived bounds")

    return BoundSelection(
        lower=lower_bound, upper=upper_bound,
        method="literature-informed; recalculated in matching ICS-background experiment",
        evidence="C", source=OCS_CLINICAL_SOURCE,
        source_url=OCS_CLINICAL_SOURCE_URL,
        interpretation=(
            f"Recalculated inverse day-10 {outcome} response limits "
            f"({100*reduction_low:.1f}–{100*reduction_high:.1f}% reduction) "
            f"using {scenario.background_ics.dose_category}-dose ICS with "
            f"{scenario.ics_runin_days}-day run-in; same OCS dosing schedule, "
            "other model coefficients held fixed. The published cohort is "
            "not the simulated ICS-background population; these are conditional "
            "model-derived bounds, not a coefficient CI or validated transfer."
        ),
    )


def recommended_tornado_endpoints(scenario: Scenario) -> dict[str, int]:
    """Return primary clinical reporting days; absent biomarkers are omitted."""
    days = ({"BEC": scenario.evaluation_days[-1],
             "FeNO": scenario.evaluation_days[-1]}
            if scenario.tornado_days is None else dict(scenario.tornado_days))
    if not set(days).issubset({"BEC", "FeNO"}):
        raise ValueError("tornado_days supports only BEC and FeNO")
    for biomarker, day in days.items():
        if not isinstance(day, int) or not 0 <= day <= scenario.followup_days:
            raise ValueError(f"Invalid tornado endpoint for {biomarker}: {day}")
        if day not in scenario.evaluation_days:
            raise ValueError(f"Tornado day {day} for {biomarker} is missing "
                             "from evaluation_days/CSV export")
    return days



def selected_bounds(scenario: Scenario, spec: ParameterSpec,
                    fraction: float = DEFAULT_FRACTION,
                    use_literature: bool = True) -> BoundSelection:
    """Use applicable audited bounds; otherwise mathematical signed ±fraction.

    For negative coefficients, the NUMERIC lower bound corresponds to
    110% of magnitude and the upper bound to 90% of magnitude. The plots
    use numeric lower/upper labels, never an ambiguous '-10%' for negatives.
    """
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie in (0, 1)")
    rule = None
    ocs_inversion_error = ""
    if use_literature:
        if (scenario.bounds_group == "OCS"
                and spec.key in ("OCS.be_marrow_release_delta",
                                 "OCS.feno_drive_delta")):
            try:
                rule = recalculate_ocs_ics_bounds(scenario, spec.key)
            except ValueError as exc:
                # Explicitly report why a conditional literature inversion
                # cannot be used; mathematical fallback is evaluated as usual.
                ocs_inversion_error = str(exc)
        if rule is None and scenario.bounds_group is not None:
            rule = _LITERATURE_BOUNDS.get((scenario.bounds_group, spec.key))
        if rule is None:
            rule = _LITERATURE_BOUNDS.get(("all", spec.key))
    if rule is not None:
        # Avoid applying a study-derived interval to a reference already
        # outside its range (e.g. if module constants are updated in future).
        tol = 1e-8 * max(1.0, abs(spec.nominal))
        if (rule.lower - tol <= spec.nominal <= rule.upper + tol
                and rule.lower <= rule.upper):
            return rule
    vals = (spec.nominal * (1 - fraction), spec.nominal * (1 + fraction))
    detail = "No complete applicable study-derived interval; deterministic test only, not a clinical uncertainty interval."
    if rule is not None:
        detail += " Audited interval did not contain the current model reference."
    if ocs_inversion_error:
        detail += f" OCS conditional inversion unavailable: {ocs_inversion_error}"
    return BoundSelection(
        min(vals), max(vals),
        "exploratory mathematical ±10%" if fraction == .10
        else f"exploratory mathematical ±{100*fraction:g}%",
        "M", "uniform relative numerical perturbation", "", detail,
    )


def selected_bounds_table(results: Mapping[str, 'SensitivityResult']) -> pd.DataFrame:
    """One row per scenario/parameter including source, actual bounds and skips."""
    records = []
    for result in results.values():
        for spec in result.parameters:
            rule = result.bounds[spec.key]
            records.append({
                "scenario": result.scenario.name,
                "parameter": spec.key,
                "reference_value": spec.nominal,
                "lower_bound": rule.lower,
                "upper_bound": rule.upper,
                "method": rule.method,
                "evidence": rule.evidence,
                "source": rule.source,
                "source_url": rule.source_url,
                "interpretation": rule.interpretation,
                "lower_status": ("valid" if (spec.key, "lower") in result.variants else "invalid"),
                "upper_status": ("valid" if (spec.key, "upper") in result.variants else "invalid"),
                "lower_reason": result.failures.get((spec.key, "lower"), ""),
                "upper_reason": result.failures.get((spec.key, "upper"), ""),
            })
    return pd.DataFrame.from_records(records)


@dataclass
class SensitivityResult:
    scenario: Scenario
    fraction: float
    reference: Trajectory
    parameters: tuple[ParameterSpec, ...]
    bounds: dict[str, BoundSelection]
    variants: dict[tuple[str, str], Trajectory]  # (parameter key, 'lower'/'upper')
    failures: dict[tuple[str, str], str]

    def summary(self) -> pd.DataFrame:
        """Absolute and relative endpoint values; every attempted bound logged."""
        records = []
        for spec in self.parameters:
            rule = self.bounds[spec.key]
            for side, value in (("lower", rule.lower), ("upper", rule.upper)):
                trajectory = self.variants.get((spec.key, side))
                error = self.failures.get((spec.key, side), "")
                for day in self.scenario.evaluation_days:
                    for outcome in ("BEC", "FeNO"):
                        reference = self.reference.measure(outcome)
                        current = (trajectory.measure(outcome)
                                   if trajectory is not None else None)
                        ref_at_day = float(reference[day])
                        ref_ratio = ref_at_day / float(reference[0])
                        if current is None:
                            endpoint = ratio = delta_pp = np.nan
                        else:
                            endpoint = float(current[day])
                            ratio = endpoint / float(current[0])
                            delta_pp = 100.0 * (ratio - ref_ratio)
                        records.append({
                            "scenario": self.scenario.name,
                            "parameter": spec.key,
                            "nominal_parameter_value": spec.nominal,
                            "bound_side": side,
                            "parameter_change_percent": (
                                100 * (value/spec.nominal - 1) if spec.nominal != 0
                                else np.nan),
                            "perturbed_parameter_value": value,
                            "lower_parameter_bound": rule.lower,
                            "upper_parameter_bound": rule.upper,
                            "method": rule.method,
                            "evidence": rule.evidence,
                            "source": rule.source,
                            "source_url": rule.source_url,
                            "interpretation": rule.interpretation,
                            "status": "valid" if current is not None else "invalid",
                            "reason": error,
                            "outcome": outcome,
                            "day": day,
                            "reference_endpoint": ref_at_day,
                            "perturbed_endpoint": endpoint,
                            "reference_percent_of_baseline": 100 * ref_ratio,
                            "perturbed_percent_of_baseline": 100 * ratio,
                            "difference_percentage_points": delta_pp,
                        })
        return pd.DataFrame.from_records(records)

def _reference_patient(scenario: Scenario) -> Patient:
    return Patient(**dict(scenario.patient_parameters))


def parameter_specs(scenario: Scenario,
                    include_physiology: bool = True,
                    include_background_ics: bool = False) -> tuple[ParameterSpec, ...]:
    """Enumerate nonzero active coefficients; ignore unimplemented/zero effects.

    The derived patient parameters are:
      - bec_total_turnover: recruitment + natural death (/day)
      - bec_recruitment_fraction: recruitment / total turnover
      - feno_response_rate: FeNO relaxation rate (/day)
    """
    specs: list[ParameterSpec] = []
    if include_physiology:
        patient = _reference_patient(scenario)
        total = patient.be_tissue_recruitment_baseline + patient.be_death_baseline
        if total <= 0:
            raise ValueError("Patient BEC turnover must be positive")
        specs.extend([
            ParameterSpec("patient", "bec_total_turnover", total),
            ParameterSpec("patient", "bec_recruitment_fraction",
                          patient.be_tissue_recruitment_baseline / total),
            ParameterSpec("patient", "feno_response_rate",
                          patient.feno_response_rate),
        ])

    routes = list(scenario.routes)
    if include_background_ics and scenario.background_ics is not None:
        routes.insert(0, scenario.background_ics)

    for route in routes:
        owner = type(route).__name__
        for attribute in _ROUTE_EFFECT_FIELDS:
            nominal = float(getattr(route, attribute))
            if nominal != 0:
                specs.append(ParameterSpec(owner, attribute, nominal))
        retention = float(route.exposure_retention)
        if 0 < retention < 1:
            specs.append(ParameterSpec(owner, "exposure_decay_rate", -log(retention)))
        trigger = float(route.trigger_exposure)
        if trigger > 0:
            specs.append(ParameterSpec(owner, "trigger_exposure", trigger))
    if len({s.key for s in specs}) != len(specs):
        raise ValueError("Duplicated route class: cannot resolve OAT parameter uniquely")
    return tuple(specs)


def _with_parameter_value(scenario: Scenario, spec: ParameterSpec,
                          value: float) -> Scenario:
    """Build a fresh scenario in which exactly one requested parameter changed."""
    if not isfinite(value):
        raise ValueError("Nonfinite perturbed coefficient")
    if spec.owner == "patient":
        original = _reference_patient(scenario)
        p = dict(scenario.patient_parameters)
        if spec.name == "feno_response_rate":
            if value <= 0:
                raise ValueError("FeNO response rate must remain positive")
            p["feno_response_rate"] = value
        elif spec.name in ("bec_total_turnover", "bec_recruitment_fraction"):
            total = (original.be_tissue_recruitment_baseline +
                     original.be_death_baseline)
            frac = original.be_tissue_recruitment_baseline / total
            if spec.name == "bec_total_turnover":
                total = value
            else:
                frac = value
            if not (total > 0 and 0 < frac < 1):
                raise ValueError("Perturbed BEC turnover or recruitment fraction invalid")
            p["be_tissue_recruitment_baseline"] = total * frac
            p["be_death_baseline"] = total * (1 - frac)
        else:
            raise ValueError(f"Unknown patient parameter {spec.name}")
        return replace(scenario, patient_parameters=p)

    route_list = list(scenario.routes)
    background = scenario.background_ics
    source_index = next((i for i, route in enumerate(route_list)
                         if type(route).__name__ == spec.owner), None)
    if source_index is not None:
        original_route = route_list[source_index]
    elif background is not None and type(background).__name__ == spec.owner:
        original_route = background
    else:
        raise ValueError(f"Route '{spec.owner}' not in scenario")

    variant_route = deepcopy(original_route)
    if spec.name == "exposure_decay_rate":
        if value <= 0:
            raise ValueError("Exposure decay rate must be positive")
        new_value = exp(-value)
        attribute = "exposure_retention"
    else:
        new_value = value
        attribute = spec.name

    if not isfinite(new_value):
        raise ValueError("Nonfinite perturbed route coefficient")
    if attribute == "exposure_retention" and not (0 <= new_value <= 1):
        raise ValueError("Exposure retention must remain between 0 and 1")
    if attribute == "trigger_exposure" and new_value < 0:
        raise ValueError("Trigger exposure cannot be negative")
    # No clipping of infeasible suppressive effects; the unchanged simulator
    # raises an error when the new rate becomes negative.
    object.__setattr__(variant_route, attribute, float(new_value))
    if source_index is not None:
        route_list[source_index] = variant_route
    else:
        background = variant_route
    return replace(scenario, routes=tuple(route_list), background_ics=background)

def run_scenario(scenario: Scenario) -> Trajectory:
    """Run a reference/perturbed scenario with fresh patients and exposures."""
    if scenario.followup_days < 1:
        raise ValueError("followup_days must be at least 1")
    if not (scenario.baseline_bec > 0 and scenario.baseline_feno > 0):
        raise ValueError("Both initial biomarkers must be positive")
    if scenario.mode == "ics_addon":
        if scenario.background_ics is None:
            raise ValueError("ics_addon requires background_ics")
        result = simulate_ics_runin_and_addons(
            observed_ics_baselines=[(scenario.baseline_bec, scenario.baseline_feno)],
            ics_route=scenario.background_ics,
            addon_routes=list(scenario.routes),
            addon_schedule=scenario.doses,
            runin_days=scenario.ics_runin_days,
            followup_days=scenario.followup_days,
            patient_parameters=[dict(scenario.patient_parameters)],
        )
        bec = np.asarray(result.addon_bec[:, 0], dtype=float)
        feno = np.asarray(result.addon_feno[:, 0], dtype=float)
    elif scenario.mode == "untreated_start":
        p = Patient(**dict(scenario.patient_parameters))
        p.bec_untreated_equilibrium = float(scenario.baseline_bec)
        p.feno_untreated_equilibrium = float(scenario.baseline_feno)
        p.cur_bec = float(scenario.baseline_bec)
        p.cur_feno = float(scenario.baseline_feno)
        sim = ModelSimulator(route_effect_list=list(scenario.routes),
                             timeframe=scenario.followup_days + 1)
        route_names = {type(route).__name__ for route in scenario.routes}
        if not set(scenario.doses).issubset(route_names):
            raise ValueError("Dosing schedule references an unavailable route")
        for day in range(scenario.followup_days + 1):
            for route_name, schedule in scenario.doses.items():
                n = schedule.get(day, 0)
                if not isinstance(n, int) or n < 0:
                    raise ValueError("Dose counts must be nonnegative integers")
                sim.treatment_history[day].extend([route_name] * n)
        sim.simulate([p])
        bec = np.asarray(sim.bec_history, dtype=float)[:, 0]
        feno = np.asarray(sim.feno_history, dtype=float)[:, 0]
    else:
        raise ValueError("mode must be 'ics_addon' or 'untreated_start'")

    if bec.shape != (scenario.followup_days + 1,) or feno.shape != bec.shape:
        raise ValueError("Unexpected trajectory size")
    if not np.all(np.isfinite(bec)) or not np.all(np.isfinite(feno)):
        raise ValueError("Non-finite model output")
    if np.min(bec) < 0 or np.min(feno) < 0:
        raise ValueError("Negative model biomarker")
    return Trajectory(day=np.arange(scenario.followup_days + 1), bec=bec, feno=feno)


def analyze_scenario(scenario: Scenario,
                     fraction: float = DEFAULT_FRACTION,
                     include_physiology: bool = True,
                     include_background_ics: bool = False,
                     use_literature: bool = True) -> SensitivityResult:
    """Compute deterministic low/reference/high OAT curves, without fitting.

    Invalid perturbations are recorded rather than clipped. A missing side
    is excluded from that band/tornado, with clear one-sided labeling.
    """
    if not 0 < fraction < 1:
        raise ValueError("fraction must be within (0, 1)")
    if not all(0 <= day <= scenario.followup_days for day in scenario.evaluation_days):
        raise ValueError("Evaluation days must lie within the simulation horizon")

    reference = run_scenario(scenario)
    specs = parameter_specs(scenario, include_physiology, include_background_ics)
    bounds: dict[str, BoundSelection] = {}
    variants: dict[tuple[str, str], Trajectory] = {}
    failures: dict[tuple[str, str], str] = {}
    for spec in specs:
        rule = selected_bounds(scenario, spec, fraction=fraction,
                               use_literature=use_literature)
        bounds[spec.key] = rule
        for side, value in (("lower", rule.lower), ("upper", rule.upper)):
            key = (spec.key, side)
            try:
                varied = _with_parameter_value(scenario, spec, value)
                variants[key] = run_scenario(varied)
            except (ValueError, FloatingPointError, OverflowError) as error:
                failures[key] = f"{type(error).__name__}: {error}"
    return SensitivityResult(scenario, fraction, reference, specs,
                             bounds, variants, failures)


def plot_sensitivity_bands(result: SensitivityResult,
                           parameters: Sequence[str] | None = None,
                           show_variants: bool = False,
                           include_fully_invalid: bool = False):
    """One row per evaluable parameter, BEC and FeNO side-by-side.

    Shaded band = pointwise min/max of reference and VALID bound trajectories.
    If one bound is infeasible, the annotation explicitly says 'one-sided'.
    Fully infeasible parameters are absent by default; see results CSV.
    """
    selected = (list(parameters) if parameters is not None
                else [spec.key for spec in result.parameters])
    known = {spec.key for spec in result.parameters}
    unknown = set(selected) - known
    if unknown:
        raise ValueError(f"Unknown parameter keys: {sorted(unknown)}")
    if not include_fully_invalid:
        selected = [name for name in selected
                    if (name, "lower") in result.variants or
                       (name, "upper") in result.variants]
    if not selected:
        raise ValueError("No valid parameter perturbations available to plot")

    fig, axes = plt.subplots(len(selected), 2,
                             figsize=(13, max(3.0, 2.7 * len(selected))),
                             squeeze=False, sharex=True)
    times = result.reference.day
    for row, name in enumerate(selected):
        lower = result.variants.get((name, "lower"))
        upper = result.variants.get((name, "upper"))
        rule = result.bounds[name]
        invalid = [side for side, traj in (("lower", lower), ("upper", upper))
                   if traj is None]
        label = (f"Literature-informed [{rule.evidence}]" if rule.evidence != "M"
                 else "Exploratory mathematical perturbation")
        for col, (metric, ylabel) in enumerate((("bec", "BEC (cells/µL)"),
                                               ("feno", "FeNO (ppb)"))):
            ax = axes[row, col]
            base_y = result.reference.measure(metric)
            series = [base_y]
            if lower is not None:
                series.append(lower.measure(metric))
            if upper is not None:
                series.append(upper.measure(metric))
            if len(series) > 1:
                envelope = np.vstack(series)
                ax.fill_between(times, np.min(envelope, axis=0),
                                np.max(envelope, axis=0), alpha=0.22,
                                label="Sensitivity band" if row == 0 else None)
            ax.plot(times, base_y, lw=1.8,
                    label="Reference" if row == 0 else None)
            if show_variants:
                if lower is not None:
                    ax.plot(times, lower.measure(metric), linestyle="--", alpha=0.7,
                            label="Lower parameter bound" if row == 0 else None)
                if upper is not None:
                    ax.plot(times, upper.measure(metric), linestyle=":", alpha=0.7,
                            label="Upper parameter bound" if row == 0 else None)
            ax.set_title(f"{name} — {metric.upper()}\n{label}", fontsize=9)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.2)
            ax.text(0.01, 0.03,
                    f"Bounds: {rule.lower:.4g} / {rule.upper:.4g}",
                    transform=ax.transAxes, ha="left", va="bottom", fontsize=7,
                    alpha=.8)
            if invalid:
                message = ("Not evaluated" if len(invalid) == 2
                           else f"One-sided: {invalid[0]} bound invalid")
                ax.text(.98, .96, message, transform=ax.transAxes,
                        ha="right", va="top", fontsize=8)
    axes[-1, 0].set_xlabel("Days since treatment start")
    axes[-1, 1].set_xlabel("Days since treatment start")
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle(f"OAT sensitivity bands: {result.scenario.name}\n"
                 "Literature-informed ranges where available; otherwise mathematical perturbations",
                 y=1.025, fontsize=11)
    fig.tight_layout()
    return fig, axes


def tornado_effect_table(result: SensitivityResult, biomarker: str,
                         endpoint_day: int | None = None,
                         min_effect_pp: float = DEFAULT_TORNADO_MIN_EFFECT_PP
                         ) -> pd.DataFrame:
    """Compute all endpoint effects, including negligible and invalid rows.

    *No rows are removed* from this table; ``informative`` only controls
    optional plotting. This makes the visual exclusion reproducible/auditable.
    Effects are differences in percentage points of the day-zero biomarker.
    """
    if endpoint_day is None:
        endpoint_day = result.scenario.evaluation_days[-1]
    if not 0 <= endpoint_day <= result.scenario.followup_days:
        raise ValueError("endpoint_day outside simulation horizon")
    if min_effect_pp < 0 or not isfinite(min_effect_pp):
        raise ValueError("min_effect_pp must be finite and nonnegative")
    reference_y = result.reference.measure(biomarker)
    ref_percent = 100.0 * float(reference_y[endpoint_day] / reference_y[0])
    rows = []
    for spec in result.parameters:
        changes = {}
        for side in ("lower", "upper"):
            variant = result.variants.get((spec.key, side))
            if variant is None:
                changes[side] = np.nan
            else:
                y = variant.measure(biomarker)
                changes[side] = float(100.0 * y[endpoint_day] / y[0] - ref_percent)
        valid = [abs(float(v)) for v in changes.values() if np.isfinite(v)]
        maximum = max(valid) if valid else np.nan
        rows.append({
            "scenario": result.scenario.name,
            "biomarker": biomarker,
            "endpoint_day": endpoint_day,
            "parameter": spec.key,
            "evidence": result.bounds[spec.key].evidence,
            "method": result.bounds[spec.key].method,
            "lower_effect_pp": changes["lower"],
            "upper_effect_pp": changes["upper"],
            "max_abs_effect_pp": maximum,
            "lower_status": "valid" if np.isfinite(changes["lower"]) else "invalid",
            "upper_status": "valid" if np.isfinite(changes["upper"]) else "invalid",
            "informative": bool(np.isfinite(maximum) and maximum >= min_effect_pp),
            "min_effect_pp": min_effect_pp,
            "reference_percent_of_baseline": ref_percent,
        })
    return pd.DataFrame.from_records(rows).sort_values(
        "max_abs_effect_pp", ascending=False, na_position="last",
    ).reset_index(drop=True)


def plot_tornado(result: SensitivityResult, biomarker: str,
                 endpoint_day: int | None = None,
                 min_effect_pp: float = DEFAULT_TORNADO_MIN_EFFECT_PP,
                 hide_zero_effects: bool = True):
    """Plot the informative OAT endpoint effects at the specified time point.

    Rows below ``min_effect_pp`` (0.01 percentage points by default) are
    excluded from the FIGURE only. All rows remain in summary/bounds exports
    and in tornado_effect_table(). One-sided rows stay labeled as such.
    """
    from matplotlib.patches import Patch

    table = tornado_effect_table(result, biomarker, endpoint_day, min_effect_pp)
    visible = (table.loc[table["informative"]].copy() if hide_zero_effects
               else table.loc[table["max_abs_effect_pp"].notna()].copy())
    if visible.empty:
        raise ValueError(
            f"No informative {biomarker} tornado rows for {result.scenario.name}; "
            f"effect threshold={min_effect_pp:g} percentage points. "
            "Full results remain in the CSV."
        )
    rows = list(visible.itertuples(index=False))
    names = [r.parameter + ("  [M]" if r.evidence == "M" else f"  [{r.evidence}]")
             for r in rows]
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1"])
    fig, ax = plt.subplots(figsize=(11, max(3.5, 0.51 * len(rows) + 1.7)))
    for idx, row in enumerate(rows):
        style = dict(hatch="///" if row.evidence == "M" else None,
                     edgecolor="0.3" if row.evidence == "M" else "none",
                     linewidth=.4)
        if np.isfinite(row.lower_effect_pp):
            ax.barh(idx - .18, row.lower_effect_pp, height=.33,
                    color=colors[0], **style)
        if np.isfinite(row.upper_effect_pp):
            ax.barh(idx + .18, row.upper_effect_pp, height=.33,
                    color=colors[1], **style)
        if row.lower_status != "valid" or row.upper_status != "valid":
            ax.text(.99, idx, "one-sided", transform=ax.get_yaxis_transform(),
                    va="center", ha="right", fontsize=7)
    ax.set_yticks(np.arange(len(names)), names)
    ax.invert_yaxis()
    ax.axvline(0, lw=1)
    ax.set_xlabel("Change vs reference (percentage points of day-0 baseline)")
    ref_percent = float(rows[0].reference_percent_of_baseline)
    day = int(rows[0].endpoint_day)
    caption = (f"Excluded |effect| < {min_effect_pp:g} percentage points "
               f"(retained in CSV)" if hide_zero_effects
               else "All valid parameter effects displayed")
    ax.set_title(f"{result.scenario.name} — {biomarker.upper()}, day {day}\n"
                 f"Reference = {ref_percent:.2f}% of baseline; {caption}", fontsize=10)
    ax.grid(axis="x", alpha=0.2)
    # Place the legend in a dedicated figure footer. An axes-anchored legend
    # can collide with the x-axis label when tight_layout() adjusts the axes,
    # especially for short tornado plots. Reserve space *before* returning
    # so saved figures and notebook previews use the same non-overlapping layout.
    fig.legend(handles=[
        Patch(facecolor=colors[0], label="Lower numeric parameter bound"),
        Patch(facecolor=colors[1], label="Upper numeric parameter bound"),
        Patch(facecolor="white", edgecolor="0.3", hatch="///",
              label="[M] exploratory mathematical perturbation"),
        Patch(facecolor="white", edgecolor="none",
              label="[A/B/C] literature-informed range"),
    ], loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=2,
       fontsize=8, frameon=False)
    fig.tight_layout(rect=(0.0, 0.16, 1.0, 1.0))
    return fig, ax


def default_scenarios(ics_category: str = "high",
                      include_exploratory_combination: bool = False) -> dict[str, Scenario]:
    """Example regimens from existing notebook; not study-level validations.

    Reference baselines and schedules are illustrations. Add-on scenarios keep
    the given BEC/FeNO at the stable-ICS baseline using the existing run-in
    experiment. These are not necessarily the exact background treatment,
    populations, or observation schedules of the referenced clinical trials.
    """
    scenarios: dict[str, Scenario] = {}
    for dose in ("low", "medium", "high"):
        ics = ICS(dose_category=dose)
        scenarios[f"ICS {dose}"] = Scenario(
            name=f"ICS {dose} initiation", mode="untreated_start",
            baseline_bec=400., baseline_feno=71., followup_days=56,
            routes=(ics,), doses={"ICS": {d: 1 for d in range(56)}},
            evaluation_days=(7, 14, 56),
            tornado_days={"BEC": 56, "FeNO": 7}, bounds_group=f"ICS {dose}",
        )

    background = ICS(dose_category=ics_category)
    def add_on(name, route, baseline, duration, doses, checks, tornado_days):
        scenarios[name] = Scenario(
            name=f"{name} on stable {ics_category}-dose ICS",
            mode="ics_addon", baseline_bec=baseline[0],
            baseline_feno=baseline[1], followup_days=duration,
            background_ics=background, routes=(route,),
            doses={type(route).__name__: doses},
            evaluation_days=checks, tornado_days=tornado_days,
            bounds_group=name,
        )

    add_on("Benralizumab", Benralizumab(), (400., 40.), 84,
           {0: 1, 28: 1, 56: 1}, (3, 28, 84), {"BEC": 3})
    add_on("Mepolizumab", Mepolizumab(), (290., 40.), 224,
           {d: 1 for d in range(0, 224, 28)}, (28, 84, 224), {"BEC": 84})
    add_on("Depemokimab", Depemokimab(), (298., 40.), 364,
           {0: 1, 182: 1}, (14, 182, 364), {"BEC": 182})
    add_on("Dupilumab", Dupilumab(), (350.9, 40.), 364,
           {0: 2, **{d: 1 for d in range(14, 364, 14)}}, (28, 168, 364),
           {"BEC": 28, "FeNO": 168})
    add_on("Tezepelumab", Tezepelumab(), (326.7, 41.4), 364,
           {d: 1 for d in range(0, 364, 28)}, (28, 168, 364),
           {"BEC": 168, "FeNO": 168})
    add_on("OCS", OCS(), (400., 60.), 40,
           {d: 1 for d in range(10)}, (2, 10, 40),
           {"BEC": 10, "FeNO": 10})

    if include_exploratory_combination:
        scenarios["Mepo + Teze"] = Scenario(
            name="Exploratory: mepolizumab + tezepelumab on ICS",
            mode="ics_addon", baseline_bec=350., baseline_feno=45.,
            followup_days=84, background_ics=background,
            routes=(Mepolizumab(), Tezepelumab()),
            doses={
                "Mepolizumab": {0: 1, 28: 1, 56: 1},
                "Tezepelumab": {0: 1, 28: 1, 56: 1},
            }, evaluation_days=(28, 84), bounds_group=None,
        )
    return scenarios


def run_default_suite(fraction: float = DEFAULT_FRACTION,
                      ics_category: str = "high",
                      include_background_ics: bool = False,
                      include_exploratory_combination: bool = False,
                      use_literature: bool = True
                      ) -> dict[str, SensitivityResult]:
    """Run defaults with reviewed complete ranges; fallback mathematical ±fraction."""
    scenarios = default_scenarios(ics_category, include_exploratory_combination)
    return {
        key: analyze_scenario(scenario, fraction=fraction,
                              include_background_ics=include_background_ics,
                              use_literature=use_literature)
        for key, scenario in scenarios.items()
    }

def combined_summary(results: Mapping[str, SensitivityResult]) -> pd.DataFrame:
    """Concatenate per-scenario endpoint tables for CSV export."""
    return pd.concat([r.summary() for r in results.values()],
                     ignore_index=True) if results else pd.DataFrame()
