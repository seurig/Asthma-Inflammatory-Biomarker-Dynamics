"""Literature comparisons, model regression checks, and publication figures.

Each public function receives study observations and experimental assumptions from
notebook cells. A successful execution is not necessarily clinical validation:
calibration, held-out, independent-study and contextual observations remain distinct.
"""

import copy
from pathlib import Path
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from patient import Patient, Cohort
from routes import ICS, Benralizumab
from simulation import (ModelSimulator, TimeStep, combine_process_rate,
                        simulate_regimen, steady_daily_activity,
                        patient_from_stable_ics_baseline,
                        simulate_ics_runin_and_addons)
from fitting import ICSFit


def _normalize(x):
    x = np.asarray(x, dtype=float)
    return x / x[0]


def _plot_line(days, values, title, ylabel, points=(), vertical=()):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(days, values, label="Model")
    for day, y, label in points:
        ax.scatter(day, y, zorder=4, label=label)
    for day in vertical:
        ax.axvline(day, linestyle="--", alpha=.5)
    ax.set(title=title, xlabel="Day", ylabel=ylabel)
    ax.legend()
    plt.show()
    return fig


def show_benralizumab(*, route, baseline_bec, single_checkpoints, repeated_checkpoints,
                      repeated_doses=(0, 28, 56), last_day=84):
    """Single-dose calibration and within-SOLANA held-out repeated-dose check."""
    single_last = max(int(p[0]) for p in single_checkpoints)
    bec, _, _ = simulate_regimen(route, baseline_bec=baseline_bec, baseline_feno=40.,
                                 last_day=single_last, dose_days=[0])
    print("Benralizumab single dose:",
          [(d, round(float(bec[d] / bec[0]), 5), target) for d, target in single_checkpoints])
    repeat, _, _ = simulate_regimen(route, baseline_bec=baseline_bec, baseline_feno=40.,
                                    last_day=last_day, dose_days=repeated_doses)
    print("Repeated dose:",
          [(d, round(float(repeat[d] / repeat[0]), 5), target)
           for d, target in repeated_checkpoints])
    _plot_line(np.arange(len(repeat)), repeat, "Benralizumab — SOLANA repeated dosing",
               "BEC [cells/µL]", vertical=repeated_doses)
    return {"single": bec, "repeated": repeat}


def show_ics_categories(*, category_parameters, low_bec_target,
                        feno_day14_targets, melhorn_feno_ratio,
                        anderson_feno_ratios, treatment_days=56,
                        baseline_bec=400., baseline_feno=71.):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    rows = []
    for cat, params in category_parameters.items():
        route = ICSFit(**params)
        b, f, _ = simulate_regimen(route, baseline_bec=baseline_bec,
                                   baseline_feno=baseline_feno,
                                   last_day=treatment_days, dose_days=range(treatment_days))
        axes[0].plot(np.arange(len(b)), _normalize(b), label=cat)
        axes[1].plot(np.arange(len(f)), _normalize(f), label=cat)
        rows.append(dict(Category=cat, BEC_day56=float(b[56]/b[0]),
                         FeNO_day14=float(f[14]/f[0]),
                         FeNO_day56=float(f[56]/f[0]),
                         Anderson_FeNO_ratio=anderson_feno_ratios.get(cat, np.nan)))
    axes[0].axhline(low_bec_target, linestyle=":", label="Melhorn low BEC fit")
    for cat, target in feno_day14_targets.items():
        axes[1].scatter([14], [target / baseline_feno], label=f"FENOtype {cat}")
    axes[1].axhline(melhorn_feno_ratio, linestyle=":", alpha=.5,
                    label="Melhorn low FeNO check")
    for ax, lab in zip(axes, ("BEC / baseline", "FeNO / baseline")):
        ax.set(xlabel="Day", ylabel=lab)
        ax.legend(fontsize=8)
    print("ICS category checks (Anderson from a different population):")
    frame = pd.DataFrame(rows).set_index("Category")
    print(frame.round(4).to_string())
    plt.show()
    return frame


def show_ics_withdrawal(*, category_parameters, baseline_feno,
                        treatment_days=56, washout_days=28,
                        external_checkpoint=(7, 20.6)):
    last = treatment_days + washout_days
    fig, ax = plt.subplots(figsize=(9, 4.5))
    rows = []
    for cat, params in category_parameters.items():
        route = ICSFit(**params)
        _, f, _ = simulate_regimen(route, baseline_bec=400., baseline_feno=baseline_feno,
                                   last_day=last, dose_days=range(treatment_days))
        ax.plot(np.arange(last+1), f, label=cat)
        rows.append({"Category":cat, "FeNO_day7":f[7],
                     "FeNO_day56":f[treatment_days], "FeNO_day84":f[-1]})
    ax.axvline(treatment_days, linestyle="--", label="ICS stopped")
    ax.axhline(baseline_feno, linestyle=":", alpha=.6)
    if external_checkpoint is not None:
        ax.scatter(*external_checkpoint, label="Mehta context", zorder=3)
    ax.set(title="ICS treatment and withdrawal", xlabel="Day", ylabel="FeNO (ppb)")
    ax.legend()
    plt.show()
    frame = pd.DataFrame(rows)
    print(frame.round(3).to_string(index=False))
    return frame


def show_dupilumab(*, route, baseline_bec, baseline_feno,
                    bec_observations, feno_day, feno_ratio,
                    last_day=364):
    dosing = [0, 0] + list(range(14, last_day, 14))
    bec, feno, _ = simulate_regimen(route, baseline_bec=baseline_bec,
                                    baseline_feno=baseline_feno,
                                    last_day=last_day, dose_days=dosing)
    print("Dupilumab BEC: day 28", bec[28]/bec[0],
          "day 364", bec[364]/bec[0])
    print("Dupilumab FeNO: day", feno_day, feno[feno_day]/feno[0],
          "target", feno_ratio)
    _plot_line(np.arange(last_day+1), bec, "Dupilumab — QUEST BEC",
               "BEC [cells/µL]",
               points=[(d, v, f"QUEST day {d}") for d, v in bec_observations.items()])
    _plot_line(np.arange(last_day+1), _normalize(feno), "Dupilumab — FeNO",
               "FeNO / baseline", points=[(feno_day, feno_ratio, "Zhang calibration")])
    return bec, feno


def show_mepolizumab(*, route, baseline_bec, baseline_feno,
                     calibration_target, calibration_day,
                     china_baseline, china_observations,
                     last_dose_day=364, withdrawal_days=112):
    mensa, _, _ = simulate_regimen(route, baseline_bec=baseline_bec,
                                   baseline_feno=baseline_feno,
                                   last_day=calibration_day,
                                   dose_days=range(0, calibration_day, 28))
    print("MENSA calibration:", float(mensa[calibration_day]),
          "target", calibration_target)
    china, _, _ = simulate_regimen(route, baseline_bec=china_baseline,
                                   baseline_feno=baseline_feno, last_day=364,
                                   dose_days=range(0, 364, 28))
    print("Chinese trial:", {d:(round(float(china[d]), 2), v)
                              for d, v in china_observations.items()})
    wd_last = last_dose_day + withdrawal_days
    withdrawal, _, _ = simulate_regimen(route, baseline_bec=baseline_bec,
                                        baseline_feno=baseline_feno, last_day=wd_last,
                                        dose_days=range(0, last_dose_day+1, 28))
    _plot_line(np.arange(len(china)), china, "Mepolizumab — Chinese phase III",
               "BEC [cells/µL]",
               points=[(d, v, f"Chinese day {d}") for d,v in china_observations.items()])
    _plot_line(np.arange(len(withdrawal)), withdrawal, "Mepolizumab — withdrawal",
               "BEC [cells/µL]",
               vertical=[last_dose_day])
    return {"mensa":mensa, "china":china, "withdrawal":withdrawal}


def show_depemokimab(*, route, swift1_baseline, swift2_baseline,
                      week2_ratio, swift1_week52_ratio, swift2_week52_ratio,
                      last_day=364, dose_days=(0, 182)):
    b1, f1, _ = simulate_regimen(route, baseline_bec=swift1_baseline,
                                 baseline_feno=40., last_day=last_day, dose_days=dose_days)
    b2, _, _ = simulate_regimen(route, baseline_bec=swift2_baseline,
                                baseline_feno=40., last_day=last_day, dose_days=dose_days)
    print("SWIFT-1:", "week 2", float(b1[14]/b1[0]), week2_ratio,
          "week 52", float(b1[last_day]/b1[0]), swift1_week52_ratio)
    print("SWIFT-2:", float(b2[last_day]/b2[0]), swift2_week52_ratio)
    assert np.allclose(f1, f1[0]), "Unexpected direct FeNO effect"
    _plot_line(np.arange(last_day+1), _normalize(b1), "Depemokimab — SWIFT-1",
               "BEC / baseline", points=[(14,week2_ratio,"Week 2 check"),
                                         (last_day,swift1_week52_ratio,"Week 52 fit")],
               vertical=[182])
    _plot_line(np.arange(last_day+1), b2, "Depemokimab — SWIFT-2",
               "BEC [cells/µL]", points=[(last_day,swift2_baseline*swift2_week52_ratio,
                                          "Week 52 external")],vertical=[182])
    return b1, b2


def show_tezepelumab(*, route, nav_bec, nav_feno, path_bec,
                     path_feno, last_day=364, dose_interval=28):
    nav_b, nav_f, _ = simulate_regimen(route, baseline_bec=nav_bec[0],
                                      baseline_feno=nav_feno[0], last_day=last_day,
                                      dose_days=range(0,last_day,dose_interval))
    path_b, path_f, _ = simulate_regimen(route, baseline_bec=path_bec[0],
                                        baseline_feno=path_feno[0], last_day=last_day,
                                        dose_days=range(0,last_day,dose_interval))
    for name, b, f, tb, tf in (("NAVIGATOR calibration", nav_b,nav_f,nav_bec,nav_feno),
                               ("PATHWAY external", path_b,path_f,path_bec,path_feno)):
        print(name, [(d, round(float(b[d]),2), tb[d]) for d in tb],
              [(d, round(float(f[d]),2), tf[d]) for d in tf])
        _plot_line(np.arange(last_day+1), b, f"Tezepelumab — {name} BEC",
                   "BEC [cells/µL]", [(d,v,f"{name} day {d}") for d,v in tb.items()])
        _plot_line(np.arange(last_day+1), f, f"Tezepelumab — {name} FeNO",
                   "FeNO [ppb]", [(d,v,f"{name} day {d}") for d,v in tf.items()])
    return {"nav_bec":nav_b,"nav_feno":nav_f,"path_bec":path_b,"path_feno":path_f}


def show_ocs(*, route, reference_bec, reference_feno, course_days,
             bec_target_ratio, feno_target_ratio, day2_feno_ratio,
             followup_day=40):
    b,f,_=simulate_regimen(route, baseline_bec=reference_bec,
                           baseline_feno=reference_feno, last_day=followup_day,
                           dose_days=range(course_days))
    print("OCS day 10 BEC ratio",b[course_days]/b[0],"target",bec_target_ratio)
    print("OCS day 10 FeNO ratio",f[course_days]/f[0],"target",feno_target_ratio)
    print("OCS day 2 FeNO ratio",f[2]/f[0],"external",day2_feno_ratio)
    _plot_line(np.arange(len(b)),_normalize(b),"OCS — BEC treatment and recovery",
               "BEC / baseline",[(course_days,bec_target_ratio,"Melhorn fit")], [course_days])
    _plot_line(np.arange(len(f)),_normalize(f),"OCS — FeNO treatment and recovery",
               "FeNO / baseline",[(2,day2_feno_ratio,"Day-2 check"),
                                  (course_days,feno_target_ratio,"Melhorn fit")], [course_days])
    return b,f


def show_ics_runin(*, baseline_bec, baseline_feno, ics_route,
                   biologic_route, runin_days, followup_days,
                   biologic_doses):
    inferred = patient_from_stable_ics_baseline(baseline_bec, baseline_feno, ics_route)
    result = simulate_ics_runin_and_addons(
        observed_ics_baselines=[(baseline_bec, baseline_feno)],
        ics_route=ics_route, addon_routes=[biologic_route],
        addon_schedule={type(biologic_route).__name__:biologic_doses},
        runin_days=runin_days, followup_days=followup_days,
    )
    ratio=float(result.addon_bec[followup_days,0]/result.addon_bec[0,0])
    print("Assumed untreated equilibrium:",
          inferred.bec_untreated_equilibrium, inferred.feno_untreated_equilibrium)
    print("ICS treated baseline:", result.addon_bec[0,0], result.addon_feno[0,0])
    print("Add-on BEC ratio at day",followup_days,":",ratio)
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for ax,y,target,label in ((axes[0],result.bec[:,0],baseline_bec,"BEC [cells/µL]"),
                              (axes[1],result.feno[:,0],baseline_feno,"FeNO [ppb]")):
        ax.plot(result.relative_days,y)
        ax.axvspan(-runin_days,0,alpha=.12,label="ICS run-in")
        ax.axhline(target,linestyle="--",label="ICS-treated reference")
        ax.axvline(0,linestyle=":",color="black",label="Biologic started")
        ax.set(xlabel="Days relative to biologic initiation",ylabel=label)
        ax.legend(fontsize=8)
    plt.show()
    return result


def show_combination_stress_test(*, observed_baselines, ics_route,
                                 addon_routes, addon_schedule,
                                 runin_days, followup_days, ocs_start=None,
                                 ocs_end=None):
    result = simulate_ics_runin_and_addons(
        observed_ics_baselines=observed_baselines, ics_route=ics_route,
        addon_routes=addon_routes, addon_schedule=addon_schedule,
        runin_days=runin_days, followup_days=followup_days,
    )
    assert np.isfinite(result.bec).all() and np.isfinite(result.feno).all()
    assert np.min(result.bec)>=0 and np.min(result.feno)>=0
    print("Combination simulation passed positivity checks.")
    print("Minimum BEC:",float(np.min(result.bec)))
    print("Minimum FeNO:",float(np.min(result.feno)))
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for ax,y,label in ((axes[0],result.addon_bec[:,0],"BEC [cells/µL]"),
                       (axes[1],result.addon_feno[:,0],"FeNO [ppb]")):
        ax.plot(np.arange(len(y)),y)
        if ocs_start is not None and ocs_end is not None:
            ax.axvspan(ocs_start,ocs_end,alpha=.14,label="OCS course")
        ax.set(xlabel="Days after add-on",ylabel=label)
        ax.legend()
    plt.show()
    return result


def compare_ics_backgrounds(*, scenarios, categories=("low","medium","high"),
                            runin_days=56):
    """Fixed measured-baseline ICS comparison: expected near invariance by design."""
    records=[]
    for study, spec in scenarios.items():
        route=spec["route"]
        name=type(route).__name__
        for category in categories:
            result=simulate_ics_runin_and_addons(
                observed_ics_baselines=[tuple(spec["baseline"])],
                ics_route=ICS(dose_category=category),
                addon_routes=[route], addon_schedule={name:spec["doses"]},
                runin_days=runin_days, followup_days=spec["followup"])
            for biomarker,day in spec["checkpoints"]:
                values=result.addon_bec[:,0] if biomarker=="BEC" else result.addon_feno[:,0]
                records.append({"Study":study,"Checkpoint":f"{biomarker} day {day}",
                                "ICS category":category,"Model ratio":float(values[day]/values[0])})
    frame=pd.DataFrame(records)
    comparison=frame.pivot(index=["Study","Checkpoint"],columns="ICS category",values="Model ratio")
    comparison=comparison[list(categories)]
    comparison["Max category difference"]=comparison[list(categories)].max(axis=1)-comparison[list(categories)].min(axis=1)
    print("ICS background category comparison:")
    print(comparison.round(6).to_string())
    print("Largest difference:",comparison["Max category difference"].max())
    return comparison


def verify_bounded_simulator(*, ics_route, mepo_route,
                             baseline_bec=290., last_day=14):
    """Model code provenance + additivity-vs-bounded diagnostic."""
    import simulation
    assert "combine_process_rate" in simulation.TimeStep.__code__.co_names
    p=Patient(bec_untreated_equilibrium=baseline_bec,cur_bec=baseline_bec)
    sim=ModelSimulator(route_effect_list=[ics_route,mepo_route],timeframe=last_day)
    for day in range(last_day):
        sim.treatment_history[day]=["ICS"]+(["Mepolizumab"] if day==0 else [])
    sim.simulate(patients=[p])
    base=p.be_marrow_release_baseline
    effects=[(route.be_marrow_release_delta,p.route_activities[type(route).__name__],
              type(route).__name__) for route in sim.route_effect_list]
    additive=base+sum(d*a for d,a,_ in effects)
    bounded=base+p.be_marrow_release_delta
    assert np.isclose(bounded,combine_process_rate(base,effects,"marrow release"))
    assert bounded>=0
    print("Old additive rate:",additive,"/day")
    print("New bounded rate:",bounded,"/day")
    print("Bounded equation verified.")
    return {"additive":additive,"bounded":bounded}


def compare_allan_high_feno(*, dose_data, medium_delta,
                             high_delta, exposure_retention,
                             trigger_exposure, medium_dose=500,
                             high_dose=1000, target_day=14):
    """Study-specific high-dose FeNO fit, not a significance test."""
    data=pd.DataFrame(dose_data)
    required={"FP_ug_day","FeNO_day1_GM","FeNO_day14_GM","Reported_GMR"}
    if not required.issubset(data.columns):
        raise ValueError(f"Allan data must include {required}")
    def ratio(delta):
        route=ICSFit(feno_drive_delta=float(delta),
                     exposure_retention=exposure_retention,
                     trigger_exposure=trigger_exposure)
        _,f,_=simulate_regimen(route,baseline_bec=300.,baseline_feno=70.,
                               last_day=target_day,dose_days=range(target_day))
        return float(f[-1]/f[0])
    medium=data.loc[data.FP_ug_day==medium_dose].iloc[0]
    high=data.loc[data.FP_ug_day==high_dose].iloc[0]
    min_ratio=ratio(-1.0)
    candidate=np.clip((float(high.Reported_GMR)-1.)/(1.-min_ratio),-1.,0.)
    print("Current medium and high coefficients:",medium_delta,high_delta)
    print("Separate high candidate:",candidate)
    print("Model plateau ratio:",ratio(medium_delta),
          "separate fit ratio:",ratio(candidate))
    print("Observed day-14 GM: medium",medium.FeNO_day14_GM,
          "high",high.FeNO_day14_GM)
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    active=data.loc[data.FP_ug_day.isin([200,medium_dose,high_dose])]
    axes[0].plot(active.FP_ug_day,active.Reported_GMR,"o-",label="Reported paired GMR")
    axes[0].axhline(ratio(medium_delta),linestyle="--",label="Plateau model")
    axes[0].scatter([high_dose],[ratio(candidate)],label="Separate high fit")
    axes[0].set(xlabel="FP µg/day",ylabel="Day14/day1 FeNO ratio")
    ab=data.loc[data.FP_ug_day.isin([medium_dose,high_dose])]
    axes[1].plot(ab.FP_ug_day,ab.FeNO_day14_GM,"o-",label="Reported day14 GM")
    axes[1].plot(ab.FP_ug_day,ab.FeNO_day1_GM*ratio(medium_delta),"s--",
                 label="Plateau model")
    axes[1].set(xlabel="FP µg/day",ylabel="Day14 FeNO (ppb)")
    for ax in axes: ax.legend(fontsize=8)
    plt.show()
    return {"fitted_high_delta":float(candidate),"plateau_ratio":ratio(medium_delta),
            "high_fit_ratio":ratio(candidate),"physical_minimum_ratio":min_ratio}


def shamal_maintenance_stepdown(*, baseline_feno, untreated_bec, pretreatment_days,
                                followup_days, benra_interval,
                                reported_reference_change,
                                low_dose_from_day=56,
                                scenarios=("High","Medium","Low")):
    """Synthetic SHAMAL maintenance-only taper, deliberately excluding AIR-only.

    Category changes preserve existing ICS route exposure. Study subgroup data
    are not randomized treatment effects; no PRN dosing is modeled.
    """
    categories={k:ICS(dose_category=k) for k in ("low","medium","high")}
    benra=Benralizumab()
    high=categories["high"]
    activity=steady_daily_activity(high)
    drive=1+high.feno_drive_delta*activity
    untreated_feno=baseline_feno/drive
    p=Patient(bec_untreated_equilibrium=untreated_bec,cur_bec=untreated_bec,
              feno_untreated_equilibrium=untreated_feno,cur_feno=untreated_feno)
    p.init_routes(["ICS","Benralizumab"])
    cohort=Cohort([p])
    for day in range(pretreatment_days):
        triggers=["ICS"]+(["Benralizumab"] if day%benra_interval==0 else [])
        TimeStep(cohort,[high,benra],triggers)
    print("Established baseline: BEC",p.cur_bec,"FeNO",p.cur_feno)
    def category(scenario,day):
        if scenario=="High":return "high"
        if scenario=="Medium":return "medium"
        if scenario=="Low":return "medium" if day<low_dose_from_day else "low"
        raise ValueError("Unknown SHAMAL scenario")
    result={}
    for scenario in scenarios:
        p2=copy.deepcopy(p)
        co=Cohort([p2])
        b=[];f=[]
        for day in range(followup_days+1):
            b.append(p2.cur_bec);f.append(p2.cur_feno)
            if day==followup_days:break
            triggers=["ICS"]+(["Benralizumab"] if day%benra_interval==0 else [])
            TimeStep(co,[categories[category(scenario,day)],benra],triggers)
        b=np.asarray(b);f=np.asarray(f)
        assert np.isfinite(b).all() and np.isfinite(f).all() and min(b)>=0 and min(f)>=0
        result[scenario]={"bec":b,"feno":f,"feno_change":f-f[0]}
    weeks=np.arange(followup_days+1)/7.
    rows=[dict(Scenario=s,Week=w,BEC=result[s]["bec"][7*w],FeNO=result[s]["feno"][7*w],
               FeNO_change=result[s]["feno_change"][7*w])
          for s in scenarios for w in (0,8,16,24,32,40,48) if 7*w<=followup_days]
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("High reference reported LS change:",reported_reference_change,"ppb")
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for s in scenarios:
        axes[0].plot(weeks,result[s]["feno_change"],label=s)
        axes[1].plot(weeks,result[s]["bec"],label=s)
    axes[0].scatter([48],[reported_reference_change],marker="X",color="black",
                    label="SHAMAL reference LS mean")
    axes[0].set(xlabel="Week",ylabel="FeNO change (ppb)",title="SHAMAL — FeNO")
    axes[1].set(xlabel="Week",ylabel="BEC [cells/µL]",title="BEC on benralizumab")
    for ax in axes:
        for week in (8,32):ax.axvline(week,linestyle=":",alpha=.5)
        ax.set_xlim(0,48)
        ax.legend(fontsize=8)
    plt.show()
    return result


def route_dashboard(*, references: dict, ics_category="low", previous_curves=None):
    """Seven-route literature-check dashboard; all observations supplied by notebook.

    Returned DataFrame is model minus published endpoint. All model curves are
    freshly simulated from the current `routes.py` and bounded `simulation.py`.
    Caller-owned `previous_curves` stores in-session trajectory snapshots.
    """
    from routes import Benralizumab, ICS, Dupilumab, Mepolizumab, Depemokimab, Tezepelumab, OCS
    import routes

    def validation_run(route, baseline_bec, baseline_feno, last_day, dose_days):
        bec, feno, _ = simulate_regimen(route, baseline_bec=baseline_bec,
                                       baseline_feno=baseline_feno,
                                       last_day=last_day, dose_days=dose_days)
        return bec, feno

    required = ['MEHTA_BASELINE_FENO', 'QUEST_BASELINE_BEC', 'CHINA_BASELINE_BEC', 'SWIFT1_BASELINE_BEC', 'SWIFT2_BASELINE_BEC', 'PATH_BEC', 'PATH_FENO', 'REFERENCE_BEC', 'REFERENCE_FENO', 'SOLANA_DAY3_RATIO', 'BENRA_DAY28_RATIO', 'SOLANA_DAY84_RATIO', 'MELHORN_BEC_TARGET_RATIO', 'FENOTYPE_DAY14_RATIO', 'MELHORN_FENO_TARGET_RATIO', 'QUEST_WEEK4_RATIO', 'QUEST_WEEK52_RATIO', 'DUPI_FENO_TARGET_RATIO', 'CHINA_WEEK4_BEC', 'CHINA_WEEK52_BEC', 'SWIFT1_WEEK2_RATIO', 'SWIFT1_WEEK52_RATIO', 'SWIFT2_WEEK52_RATIO', 'OCS_BEC_TARGET_RATIO', 'OCS_FENO_TARGET_RATIO', 'MEHTA_DAY7_FENO', 'OCS_2023_BEC_RATIO', 'OCS_2023_FENO_RATIO', 'OCS_DAY2_FENO_RATIO']
    missing = set(required) - set(references)
    if missing:
        raise ValueError(f"Dashboard missing reference values: {sorted(missing)}")
    MEHTA_BASELINE_FENO = references["MEHTA_BASELINE_FENO"]
    QUEST_BASELINE_BEC = references["QUEST_BASELINE_BEC"]
    CHINA_BASELINE_BEC = references["CHINA_BASELINE_BEC"]
    SWIFT1_BASELINE_BEC = references["SWIFT1_BASELINE_BEC"]
    SWIFT2_BASELINE_BEC = references["SWIFT2_BASELINE_BEC"]
    PATH_BEC = references["PATH_BEC"]
    PATH_FENO = references["PATH_FENO"]
    REFERENCE_BEC = references["REFERENCE_BEC"]
    REFERENCE_FENO = references["REFERENCE_FENO"]
    SOLANA_DAY3_RATIO = references["SOLANA_DAY3_RATIO"]
    BENRA_DAY28_RATIO = references["BENRA_DAY28_RATIO"]
    SOLANA_DAY84_RATIO = references["SOLANA_DAY84_RATIO"]
    MELHORN_BEC_TARGET_RATIO = references["MELHORN_BEC_TARGET_RATIO"]
    FENOTYPE_DAY14_RATIO = references["FENOTYPE_DAY14_RATIO"]
    MELHORN_FENO_TARGET_RATIO = references["MELHORN_FENO_TARGET_RATIO"]
    QUEST_WEEK4_RATIO = references["QUEST_WEEK4_RATIO"]
    QUEST_WEEK52_RATIO = references["QUEST_WEEK52_RATIO"]
    DUPI_FENO_TARGET_RATIO = references["DUPI_FENO_TARGET_RATIO"]
    CHINA_WEEK4_BEC = references["CHINA_WEEK4_BEC"]
    CHINA_WEEK52_BEC = references["CHINA_WEEK52_BEC"]
    SWIFT1_WEEK2_RATIO = references["SWIFT1_WEEK2_RATIO"]
    SWIFT1_WEEK52_RATIO = references["SWIFT1_WEEK52_RATIO"]
    SWIFT2_WEEK52_RATIO = references["SWIFT2_WEEK52_RATIO"]
    OCS_BEC_TARGET_RATIO = references["OCS_BEC_TARGET_RATIO"]
    OCS_FENO_TARGET_RATIO = references["OCS_FENO_TARGET_RATIO"]
    MEHTA_DAY7_FENO = references["MEHTA_DAY7_FENO"]
    OCS_2023_BEC_RATIO = references["OCS_2023_BEC_RATIO"]
    OCS_2023_FENO_RATIO = references["OCS_2023_FENO_RATIO"]
    OCS_DAY2_FENO_RATIO = references["OCS_DAY2_FENO_RATIO"]

    benra_route = routes.Benralizumab()
    mepo_route = routes.Mepolizumab()
    depe_route = routes.Depemokimab()
    dupi_route = routes.Dupilumab()
    teze_route = routes.Tezepelumab()

    ocs_route = routes.OCS()
    ics_route = routes.ICS(dose_category=ics_category)

    # Fresh simulations (no cached arrays from earlier notebook cells).
    b_single, _ = validation_run(benra_route, 400, 40, 28, [0])
    b_repeat, _ = validation_run(benra_route, 400, 40, 84, [0, 28, 56])
    i_bec, _ = validation_run(ics_route, 400, 71, 56, range(56))
    _, i_feno = validation_run(ics_route, 400, MEHTA_BASELINE_FENO, 84, range(56))
    d_bec, d_feno = validation_run(
        dupi_route, QUEST_BASELINE_BEC, 40, 364,
        [0, 0] + list(range(14, 364, 14)),  # 400 mg loading, then 200 mg Q2W
    )
    m_china, _ = validation_run(mepo_route, CHINA_BASELINE_BEC, 40, 364, range(0, 364, 28))
    depe_one, _ = validation_run(depe_route, SWIFT1_BASELINE_BEC, 40, 364, [0, 182])
    depe_two, _ = validation_run(depe_route, SWIFT2_BASELINE_BEC, 40, 364, [0, 182])
    t_bec, t_feno = validation_run(
        teze_route, PATH_BEC[0], PATH_FENO[0], 364, range(0, 364, 28),
    )
    o_bec, o_feno = validation_run(ocs_route, REFERENCE_BEC, REFERENCE_FENO, 40, range(10))


    # Memory-only pre-change reference: first execution saves the curves;
    # rerunning in the SAME Colab runtime overlays the originals.
    # To reset it manually: ROUTE_VALIDATION_REFERENCE.clear()
    ROUTE_VALIDATION_REFERENCE = previous_curves if previous_curves is not None else {}

    fig, axes = plt.subplots(7, 2, figsize=(18, 30), constrained_layout=True)
    residuals = []


    def validation_panel(ax, key, values, observations, title,
                         ylabel="Ratio to baseline", first_day=0,
                         event_days=()):
        x = np.arange(first_day, first_day + len(values))
        y = np.asarray(values, dtype=float)
        if key in ROUTE_VALIDATION_REFERENCE:
            previous_x, previous_y = ROUTE_VALIDATION_REFERENCE[key]
            ax.plot(previous_x, previous_y, "--", alpha=0.55,
                    linewidth=1.4, label="Pre-change reference")
        else:
            ROUTE_VALIDATION_REFERENCE[key] = (x.copy(), y.copy())

        ax.plot(x, y, linewidth=1.8, label="Current model")
        for day, observed, name, status in observations:
            marker = {"fit": "o", "check": "D", "context": "x"}[status]
            ax.scatter(day, observed, marker=marker, s=48, zorder=5,
                       label=f"{name} [{status}]")
            if day in x:
                predicted = y[int(day - first_day)]
                residuals.append((key, name, status, predicted, observed,
                                  predicted - observed))
        for day in event_days:
            ax.axvline(day, linestyle=":", alpha=0.65)
        ax.set(title=title, xlabel="Day", ylabel=ylabel)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="best")


    # Row 1: BENRALIZUMAB — both panels BEC only.
    validation_panel(
        axes[0, 0], "benra_single", b_single / b_single[0],
        [(3, SOLANA_DAY3_RATIO, "SOLANA day 3", "fit"),
         (28, BENRA_DAY28_RATIO, "Single-dose day 28", "fit")],
        "Benralizumab — single-dose BEC fitting endpoints",
    )
    validation_panel(
        axes[0, 1], "benra_repeated", b_repeat / b_repeat[0],
        [(84, SOLANA_DAY84_RATIO, "SOLANA day 84", "check")],
        "Benralizumab — held-out repeated-dose BEC (same trial)",
        event_days=(28, 56),
    )

    # Row 2: ICS — BEC and FeNO/withdrawal.
    validation_panel(
        axes[1, 0], "ics_bec", i_bec / i_bec[0],
        [(56, MELHORN_BEC_TARGET_RATIO, "Melhorn BEC day 56", "fit")],
        "ICS — 8-week BEC",
    )
    validation_panel(
        axes[1, 1], "ics_feno", i_feno / i_feno[0],
        [(7, MEHTA_DAY7_FENO / MEHTA_BASELINE_FENO, "Mehta day 7", "check"),
         (14, FENOTYPE_DAY14_RATIO, "FENOtype day 14", "fit"),
         (56, MELHORN_FENO_TARGET_RATIO, "Melhorn day 56", "check"),
         (84, 1.0, "Baseline recovery", "context")],
        "ICS — FeNO treatment and washout",
        event_days=(56,),
    )

    # Row 3: DUPILUMAB — week-52 BEC is a structural mismatch,
    # not an independent trial; FeNO has only the fitted endpoint.
    validation_panel(
        axes[2, 0], "dupi_bec", d_bec / d_bec[0],
        [(28, QUEST_WEEK4_RATIO, "QUEST week 4", "fit"),
         (364, QUEST_WEEK52_RATIO, "QUEST week 52", "check")],
        "Dupilumab — QUEST BEC transient increase",
    )
    validation_panel(
        axes[2, 1], "dupi_feno", d_feno / d_feno[0],
        [(168, DUPI_FENO_TARGET_RATIO, "Zhang week 24", "fit")],
        "Dupilumab — FeNO (calibration only)",
    )

    # Row 4: MEPOLIZUMAB — external Chinese trial.
    validation_panel(
        axes[3, 0], "mepo_china", m_china / m_china[0],
        [(28, CHINA_WEEK4_BEC / CHINA_BASELINE_BEC, "Chinese week 4", "check"),
         (364, CHINA_WEEK52_BEC / CHINA_BASELINE_BEC, "Chinese week 52", "check")],
        "Mepolizumab — Chinese phase III BEC (external)",
    )
    axes[3, 1].axis("off")

    # Row 5: DEPEMOKIMAB — early SWIFT-1 check and external SWIFT-2.
    validation_panel(
        axes[4, 0], "depe_swift1", depe_one / depe_one[0],
        [(14, SWIFT1_WEEK2_RATIO, "SWIFT-1 week 2", "check"),
         (364, SWIFT1_WEEK52_RATIO, "SWIFT-1 week 52", "fit")],
        "Depemokimab — SWIFT-1 BEC",
        event_days=(182,),
    )
    validation_panel(
        axes[4, 1], "depe_swift2", depe_two / depe_two[0],
        [(364, SWIFT2_WEEK52_RATIO, "SWIFT-2 week 52", "check")],
        "Depemokimab — SWIFT-2 BEC (external)",
        event_days=(182,),
    )

    # Row 6: TEZEPELUMAB — PATHWAY independent BEC and FeNO.
    validation_panel(
        axes[5, 0], "teze_bec", t_bec / t_bec[0],
        [(28, PATH_BEC[28] / PATH_BEC[0], "PATHWAY week 4", "check"),
         (364, PATH_BEC[364] / PATH_BEC[0], "PATHWAY week 52", "check")],
        "Tezepelumab — PATHWAY BEC (external)",
    )
    validation_panel(
        axes[5, 1], "teze_feno", t_feno / t_feno[0],
        [(28, PATH_FENO[28] / PATH_FENO[0], "PATHWAY week 4", "check"),
         (364, PATH_FENO[364] / PATH_FENO[0], "PATHWAY week 52", "check")],
        "Tezepelumab — PATHWAY FeNO (external)",
    )

    # Row 7: OCS — fitted day-10 magnitude, independent early FeNO
    # timing, and related-cohort day-10 observations.
    validation_panel(
        axes[6, 0], "ocs_bec", o_bec / o_bec[0],
        [(10, OCS_BEC_TARGET_RATIO, "Melhorn 2024 day 10", "fit"),
         (10, OCS_2023_BEC_RATIO, "Melhorn 2023 day 10", "context")],
        "OCS — BEC, 10-day course and recovery", event_days=(10,),
    )
    validation_panel(
        axes[6, 1], "ocs_feno", o_feno / o_feno[0],
        [(2, OCS_DAY2_FENO_RATIO, "Day-2 study", "check"),
         (10, OCS_FENO_TARGET_RATIO, "Melhorn 2024 day 10", "fit"),
         (10, OCS_2023_FENO_RATIO, "Melhorn 2023 day 10", "context")],
        "OCS — FeNO, 10-day course and recovery", event_days=(10,),
    )

    fig.suptitle("Route validation and literature-consistency dashboard", fontsize=18)
    plt.show()

    print("\nModel minus reported value (ratios):")
    print(f"{'Panel':<17} {'Checkpoint':<25} {'Type':<8} {'Model':>9} {'Reported':>9} {'Delta':>9}")
    for key, name, status, model, observed, delta in residuals:
        print(f"{key:<17} {name:<25} {status:<8} {model:9.3f} {observed:9.3f} {delta:+9.3f}")
    print("\nLegend: fit = calibration; check = held-out/other-study comparison;"
          " context = qualitative or non-comparable benchmark.")


    return pd.DataFrame(residuals, columns=["Panel", "Checkpoint", "Type", "Model", "Reported", "Delta"])


# ============================================================
# Evidence classification and error reporting (additive audit)
# ============================================================
# These labels describe how the existing notebook used each observation;
# source/dose/endpoint comparability must still be checked against the papers.
# Deliberately separate calibration, within-study checks, external studies and
# exploratory/contextual observations. Neither numerical positivity nor a
# reproducible figure demonstrates clinical validation.

_DASHBOARD_EVIDENCE = {
    # (dashboard panel, printed checkpoint): (study, biomarker, role, note)
    ("benra_single", "SOLANA day 3"):
        ("SOLANA", "BEC", "calibration", "Fitted depletion parameter"),
    ("benra_single", "Single-dose day 28"):
        ("Real-life first-dose benralizumab", "BEC", "calibration", "Second fitting target from a different study"),
    ("benra_repeated", "SOLANA day 84"):
        ("SOLANA", "BEC", "within-study consistency", "SOLANA day 3 contributed to calibration; repeated-dose regimen was not fitted"),
    ("ics_bec", "Melhorn BEC day 56"):
        ("Melhorn ICS", "BEC", "calibration", "Low-dose ICS BEC coefficient fitted to this endpoint"),
    ("ics_feno", "Mehta day 7"):
        ("Mehta", "FeNO", "exploratory check", "Older notebook marks this as contextual; verify clinical regimen/dose before external validation"),
    ("ics_feno", "FENOtype day 14"):
        ("FENOtype", "FeNO", "calibration", "Fitted ICS FeNO response; dashboard default low category"),
    ("ics_feno", "Melhorn day 56"):
        ("Melhorn ICS", "FeNO", "within-study consistency", "Cross-biomarker checkpoint from study used to fit ICS BEC; low-dose category only"),
    ("ics_feno", "Baseline recovery"):
        ("Illustrative model reference", "FeNO", "exploratory check", "Assumed ratio 1.0; not an observed trial endpoint"),
    ("dupi_bec", "QUEST week 4"):
        ("QUEST", "BEC", "calibration", "Week-4 BEC used to fit recruitment coefficient"),
    ("dupi_bec", "QUEST week 52"):
        ("QUEST", "BEC", "within-study consistency", "Nonfitted long-term outcome; known structural mismatch"),
    ("dupi_feno", "Zhang week 24"):
        ("Zhang Asia-Pacific phase III (2025)", "FeNO", "calibration", "Target used to fit FeNO drive; not a separate validation cohort"),
    ("mepo_china", "Chinese week 4"):
        ("Chinese phase III mepolizumab", "BEC", "external validation", "Separate trial from MENSA calibration; confirm dose, endpoint summary and background care"),
    ("mepo_china", "Chinese week 52"):
        ("Chinese phase III mepolizumab", "BEC", "external validation", "Separate trial from MENSA calibration; confirm dose, endpoint summary and background care"),
    ("depe_swift1", "SWIFT-1 week 2"):
        ("SWIFT-1", "BEC", "within-study consistency", "Nonfitted early response from the SWIFT-1 calibration trial"),
    ("depe_swift1", "SWIFT-1 week 52"):
        ("SWIFT-1", "BEC", "calibration", "Week-52 BEC used to fit depemokimab coefficient"),
    ("depe_swift2", "SWIFT-2 week 52"):
        ("SWIFT-2", "BEC", "external validation", "Distinct trial in same development program; separate from SWIFT-1 coefficient fit"),
    ("teze_bec", "PATHWAY week 4"):
        ("PATHWAY", "BEC", "external validation", "Separate study from NAVIGATOR multi-endpoint calibration"),
    ("teze_bec", "PATHWAY week 52"):
        ("PATHWAY", "BEC", "external validation", "Separate study from NAVIGATOR multi-endpoint calibration"),
    ("teze_feno", "PATHWAY week 4"):
        ("PATHWAY", "FeNO", "external validation", "Separate study from NAVIGATOR multi-endpoint calibration"),
    ("teze_feno", "PATHWAY week 52"):
        ("PATHWAY", "FeNO", "external validation", "Separate study from NAVIGATOR multi-endpoint calibration"),
    ("ocs_bec", "Melhorn 2024 day 10"):
        ("Melhorn 2024 OCS", "BEC", "calibration", "Day-10 BEC magnitude used to fit OCS coefficient"),
    ("ocs_bec", "Melhorn 2023 day 10"):
        ("Melhorn 2023 OCS", "BEC", "exploratory check", "Earlier related cohort; transferability not established"),
    ("ocs_feno", "Day-2 study"):
        ("Early OCS FeNO study", "FeNO", "exploratory check", "Independent publication but study design and endpoint comparability need verification"),
    ("ocs_feno", "Melhorn 2024 day 10"):
        ("Melhorn 2024 OCS", "FeNO", "calibration", "Day-10 FeNO magnitude used to fit OCS coefficient"),
    ("ocs_feno", "Melhorn 2023 day 10"):
        ("Melhorn 2023 OCS", "FeNO", "exploratory check", "Earlier related cohort; transferability not established"),
}


def audit_dashboard_residuals(dashboard_residuals: pd.DataFrame) -> pd.DataFrame:
    """Classify the existing route_dashboard result, preserving original columns.

    This is a preliminary source-use audit, not a clinical trial risk-of-bias
    assessment. Returns one row per model-versus-publication checkpoint.
    Only ratios eligible for quantitative comparison receive percentage-point
    error columns. Contextual points are deliberately excluded.
    """
    required = {"Panel", "Checkpoint", "Type", "Model", "Reported", "Delta"}
    if not required.issubset(dashboard_residuals.columns):
        raise ValueError(f"Expected route_dashboard columns {sorted(required)}")
    rows = []
    for row in dashboard_residuals.itertuples(index=False):
        record = row._asdict()
        key = (record["Panel"], record["Checkpoint"])
        if key not in _DASHBOARD_EVIDENCE:
            raise ValueError(f"No evidence classification for dashboard observation: {key}")
        study, biomarker, role, note = _DASHBOARD_EVIDENCE[key]
        # Context observations are not scored even if a numerical value exists.
        eligible = role != "exploratory check"
        model, reported = float(record["Model"]), float(record["Reported"])
        err = model - reported
        if not np.isclose(err, float(record["Delta"]), atol=1e-8, rtol=0):
            raise ValueError(f"Residual mismatch for {key}")
        record.update({
            "Study": study,
            "Biomarker": biomarker,
            "EvidenceRole": role,
            "Units": "ratio of baseline",
            "QualifyingNote": note,
            "ScoreEligible": bool(eligible),
            "SignedError": err,
            "AbsoluteError": abs(err),
            "SignedError_pp": 100 * err if eligible else np.nan,
            "AbsoluteError_pp": 100 * abs(err) if eligible else np.nan,
        })
        rows.append(record)
    return pd.DataFrame(rows)


def summarize_dashboard_errors(audited: pd.DataFrame) -> pd.DataFrame:
    """Descriptive unweighted checkpoint errors, per study/biomarker/role.

    All scored values are ratios to a study-specific baseline. Report errors
    as percentage points of baseline, separately by biomarker and study.
    Contextual estimates are excluded from scoring.
    """
    columns = {"Study", "Biomarker", "EvidenceRole", "ScoreEligible", "SignedError_pp"}
    if not columns.issubset(audited.columns):
        raise ValueError("Pass output from audit_dashboard_residuals")
    subset = audited.loc[audited["ScoreEligible"]].copy()
    if subset.empty:
        return pd.DataFrame(columns=["EvidenceRole", "Study", "Biomarker", "n_checkpoints", "MAE_pp", "RMSE_pp", "MeanBias_pp", "MaxAbsError_pp"])
    out = []
    for (role, study, biomarker), group in subset.groupby(
            ["EvidenceRole", "Study", "Biomarker"], sort=True):
        e = group["SignedError_pp"].to_numpy(dtype=float)
        out.append({
            "EvidenceRole": role,
            "Study": study,
            "Biomarker": biomarker,
            "n_checkpoints": len(e),
            "MAE_pp": float(np.mean(np.abs(e))),
            "RMSE_pp": float(np.sqrt(np.mean(e**2))),
            "MeanBias_pp": float(np.mean(e)),
            "MaxAbsError_pp": float(np.max(np.abs(e))),
        })
    return pd.DataFrame(out)


def withdrawal_error_metrics(curve, observations, *, group, model, **metadata):
    """Descriptive errors at the original COMET withdrawal visits; no fitting."""
    obs = observations.query("arm == 'stop'").sort_values('day')
    idx = obs.day.to_numpy(dtype=int)
    observed = obs.published_LS_mean_BEC_cells_uL.to_numpy()
    rows = []
    for window, mask in [('W4–12', idx <= 84), ('W4–52', idx <= 364)]:
        e = (np.asarray(curve)[idx] - observed)[mask]
        rows.append(dict(group=group, model=model, window=window, n=len(e),
                         MAE=np.mean(abs(e)), RMSE=np.sqrt(np.mean(e**2)),
                         bias=np.mean(e), **metadata))
    return rows


def empirical_recovery(days, *, baseline_bec, asymptote, delay_days, rate):
    """Exponential recovery with an externally supplied reference and lag."""
    return asymptote - (asymptote - baseline_bec) * np.exp(-rate * np.maximum(np.asarray(days) - delay_days, 0))


def cosmos_recovery_curves(days, *, baseline_bec, asymptote, half_life_days,
                          cosmos_early_bec, cosmos_late_bec, cosmos_early_day,
                          cosmos_late_day, days_since_last_dose):
    """Empirical references anchored in COSMOS, without COMET follow-up fitting.

    COSMOS times are since last administration; output times are since COMET
    randomization. Immediate/delayed references inherit the exposure half-life.
    """
    if not asymptote > cosmos_late_bec > cosmos_early_bec:
        raise ValueError('COSMOS anchors must lie below the recovery asymptote.')
    if half_life_days <= 0 or cosmos_late_day <= cosmos_early_day:
        raise ValueError('Invalid recovery timing.')
    k = np.log(2) / half_life_days
    log_ratio = np.log((asymptote - cosmos_late_bec) / (asymptote - cosmos_early_bec))
    lag = cosmos_late_day - days_since_last_dose + log_ratio / k
    gradual = -log_ratio / (cosmos_late_day - cosmos_early_day)
    return {
        'delayed': empirical_recovery(days, baseline_bec=baseline_bec, asymptote=asymptote, delay_days=lag, rate=k),
        'gradual': empirical_recovery(days, baseline_bec=baseline_bec, asymptote=asymptote, delay_days=0, rate=gradual),
        'immediate': empirical_recovery(days, baseline_bec=baseline_bec, asymptote=asymptote, delay_days=0, rate=k),
    }


def comet_comparator_tables(observations, output, *, baseline_bec, historical_bec,
                             continuation_bec, days_since_last_dose, half_life_days,
                             cosmos_early_bec, cosmos_late_bec, cosmos_early_day,
                             cosmos_late_day):
    """Generate COMET empirical recovery and continuation comparison tables."""
    DIR=Path(output)
    OBS=observations
    assert len(OBS)==26 and set(OBS['arm'])=={'stop','continue'}
    stop=OBS.loc[OBS.arm=='stop'].sort_values('week').reset_index(drop=True)
    cont=OBS.loc[OBS.arm=='continue'].sort_values('week').reset_index(drop=True)
    assert np.array_equal(stop.week.values,np.arange(4,53,4))
    assert np.array_equal(stop.week.values,cont.week.values)
    assert int(stop.published_LS_mean_BEC_cells_uL.iloc[0])==80

    # Shared COMET data available BEFORE prospective follow-up observations.
    B0=baseline_bec             # COMET day 0, 4 weeks after last pre-randomization dose
    BINF=historical_bec          # COMET historical pre-mepolizumab BEC, stop arm
    T_COMET_SINCE_LAST=days_since_last_dose

    # Fixed prior 19-day exposure time scale, shared with the existing simple
    # comparator; not a literature-estimated washout recovery half-life.
    H19=half_life_days
    K19=np.log(2.0)/H19

    # External COSMOS paper, after last mepolizumab 100 mg SC:
    # week 52 = last dose week 48 + 28 d (48 cells/uL);
    # week 60 = last dose week 48 + 84 d (159 cells/uL).
    COSMOS_AT_LAST_28D=cosmos_early_bec
    COSMOS_AT_LAST_84D=cosmos_late_bec
    S_C0=cosmos_early_day
    S_C1=cosmos_late_day
    assert BINF>COSMOS_AT_LAST_84D>COSMOS_AT_LAST_28D

    # Comparator A: delayed exponential, fixed recovery k from prior model.
    # For s days after last dose, COSMOS 159 = BINF-(BINF-48)exp[-k(s-tau)]
    # at s=84. Solve tau using COSMOS data, never COMET follow-up values.
    TAU_SINCE_LAST=S_C1+np.log((BINF-COSMOS_AT_LAST_84D)/(BINF-COSMOS_AT_LAST_28D))/K19
    TAU_FROM_COMET_RANDOMIZATION=TAU_SINCE_LAST-T_COMET_SINCE_LAST
    assert 0<TAU_FROM_COMET_RANDOMIZATION<100

    # Comparator B: gradual exponential starting at the 28-day observed
    # COSMOS exit value. Recovery k is derived from COSMOS (48 at 28d and
    # 159 at 84d) with shared asymptote BINF=300, not from COMET.
    K_COSMOS_SLOW=-np.log((BINF-COSMOS_AT_LAST_84D)/(BINF-COSMOS_AT_LAST_28D))/(S_C1-S_C0)
    HALF_LIFE_COSMOS_SLOW=np.log(2)/K_COSMOS_SLOW

    def recovery(t, k, delay=0, b0=B0, asymptote=BINF):
        arr=np.asarray(t,dtype=float)
        return asymptote-(asymptote-b0)*np.exp(-k*np.maximum(0,arr-delay))


    def preds(t):
        """All parameters fixed externally or from COMET day 0/historical baseline."""
        return {
            'reference_immediate_19d': recovery(t,K19,0),
            'cosmos_delayed_19d': recovery(t,K19,TAU_FROM_COMET_RANDOMIZATION),
            'cosmos_gradual_66p85d': recovery(t,K_COSMOS_SLOW,0),
        }

    # Generate reproducible visit-level comparison data.
    result=stop[['week','day','published_LS_mean_BEC_cells_uL','published_SE_log',
                 'model_BEC_cells_uL','model_BEC_unaligned_cells_uL']].copy()
    result.rename(columns={'published_LS_mean_BEC_cells_uL':'observed_BEC_cells_uL',
                           'model_BEC_cells_uL':'semi_mechanistic_BEC_cells_uL'},inplace=True)
    for name,values in preds(result.day.values).items():
        result[name+'_BEC_cells_uL']=values

    pcols=['semi_mechanistic_BEC_cells_uL']+[name+'_BEC_cells_uL' for name in preds(np.array([0])).keys()]
    for p in pcols:
        result[p.replace('BEC_cells_uL','signed_error_cells_uL')]=result[p]-result['observed_BEC_cells_uL']
        result[p.replace('BEC_cells_uL','abs_error_cells_uL')]=np.abs(result[p]-result['observed_BEC_cells_uL'])
    result.to_csv(DIR/'COMET_stronger_comparators_checkpoints.csv',index=False,float_format='%.10f')

    rows=[]
    for win, mask in [('weeks4_to_12',result.week.isin([4,8,12])),
                      ('weeks4_to_52',result.week.isin(range(4,53,4)))]:
        sub=result.loc[mask]
        for p in pcols:
            err=sub[p]-sub['observed_BEC_cells_uL']
            rows.append(dict(window=win,model=p.replace('_BEC_cells_uL',''),n_timepoints=len(sub),
                            MAE_cells_uL=float(np.mean(abs(err))),
                            RMSE_cells_uL=float(np.sqrt(np.mean(err**2))),
                            mean_signed_error_cells_uL=float(np.mean(err)),
                            maximum_abs_error_cells_uL=float(np.max(abs(err)))))
    summary=pd.DataFrame(rows)
    summary.to_csv(DIR/'COMET_stronger_comparators_metrics.csv',index=False,float_format='%.10f')

    # Include reported ongoing-treatment arm for completeness; all empirical
    # reference curves hold the observed day-0 continuation BEC constant at 50.
    cont_rows=[]
    for _,row in cont.iterrows():
        cont_rows.append(dict(week=int(row.week),observed_BEC_cells_uL=row.published_LS_mean_BEC_cells_uL,
                              semi_mechanistic_BEC_cells_uL=row.model_BEC_cells_uL,
                              constant_empirical_BEC_cells_uL=continuation_bec))
    cont_df=pd.DataFrame(cont_rows)
    cont_df.to_csv(DIR/'COMET_continuation_arm_reference.csv',index=False)

    # Save all inputs/derived parameters, including explicit source status.
    params=pd.DataFrame([
        ('COMET baseline BEC, withdrawal',B0,'cells/uL','COMET trial Table 1','observed, COMET baseline'),
        ('COMET historical pre-mepo BEC, withdrawal',BINF,'cells/uL','COMET Supplement E3','observed, COMET pre-treatment'),
        ('COMET randomization since last dose',T_COMET_SINCE_LAST,'days','COMET trial protocol','observed trial schedule'),
        ('COSMOS 28d after last dose',COSMOS_AT_LAST_28D,'cells/uL','Ortega et al 2019, COSMOS','external summary, source; possible patient overlap'),
        ('COSMOS 84d after last dose',COSMOS_AT_LAST_84D,'cells/uL','Ortega et al 2019, COSMOS','external summary, source; possible patient overlap'),
        ('Reference mepolizumab 19d half-life',H19,'days','unchanged original simulator exposure half-life','inherited model assumption, NOT empirical biomarker half-life'),
        ('Delayed comparator lag after last dose',TAU_SINCE_LAST,'days','derived COSMOS 28/84d + 19d assumption','conditionally derived'),
        ('Delayed comparator lag after COMET randomization',TAU_FROM_COMET_RANDOMIZATION,'days','above minus 28d','derived, not fit to COMET outcomes'),
        ('Gradual comparator recovery half-life',HALF_LIFE_COSMOS_SLOW,'days','derived COSMOS 28/84d','conditional on 300 asymptote'),
    ],columns=['parameter','value','unit','source','interpretation'])
    params.to_csv(DIR/'COMET_external_comparator_parameters.csv',index=False)


def verify_outputs(tables, reference, figures):
    """Compare regenerated numerical fields with archived revision tables."""
    tables, reference, figures = map(Path,(tables,reference,figures))
    rows=[]
    keys={'Calibration_Target_Residuals_17.csv':['Input_ID'], 'Dashboard_25_Evidence_Role_Audit.csv':['#','Checkpoint','Dashboard role'], 'primary_external_checkpoints.csv':['Study','Biomarker','Day'], 'alternate_ics_category_checks.csv':['Study','Biomarker','Day','Assumed_ICS_category'], 'paper_checkpoint_audit.csv':['Panel','Checkpoint','EvidenceRole'], 'sensitivity_bounds_used.csv':['scenario','parameter','evidence','lower_status','upper_status'], 'sensitivity_oat_hybrid.csv':['scenario','parameter','bound_side','outcome','day','status'], 'sensitivity_tornado_effects.csv':['scenario','parameter','biomarker','endpoint_day','informative'], 'followup_metrics.csv':['group','model','window'], 'calibration_equivalent_parameters.csv':['trough_convention','status']}
    keys.update({
        "COMET_external_comparator_parameters.csv": ["parameter", "unit"],
        "COMET_stronger_comparators_metrics.csv": ["window", "model"],
        "regenerated_visit_metrics.csv": ["arm", "window"],
        "comet_longitudinal_checkpoint_comparison.csv": ["arm", "week", "day"],
        "validation_checkpoint_audit.csv": ["Panel", "Checkpoint", "EvidenceRole"],
        "validation_error_summary.csv": ["EvidenceRole", "Study", "Biomarker"],
        "empirical_comparator_checkpoint_audit_reconstructed.csv": ["study", "biomarker", "day"],
        "conditional_untreated_references.csv": ["Study", "Assumed_ICS_category"],
    })
    for expected in sorted(reference.glob('*.csv')):
        name=expected.name
        compare_columns=['Procedure','Input_IDs'] if name=='Calibration_Methods_13.csv' else None
        actual=tables/name
        if not actual.exists():
            rows.append(dict(file=name,passed=False,detail='Missing output',max_abs_difference=np.nan));continue
        a,b=pd.read_csv(actual),pd.read_csv(expected)
        problems=[]; maxdiff=0.; count=0
        if len(a)!=len(b): problems.append(f'rows {len(a)} vs {len(b)}')
        else:
            for col in (compare_columns or list(b.columns)):
                if col not in a:
                    if pd.api.types.is_numeric_dtype(b[col]) or col in keys.get(name,[]): problems.append('missing '+col)
                    continue
                if compare_columns is None and not pd.api.types.is_numeric_dtype(b[col]) and col not in keys.get(name,[]): continue
                if pd.api.types.is_numeric_dtype(b[col]) and not pd.api.types.is_bool_dtype(b[col]):
                    x=pd.to_numeric(a[col],errors='coerce').to_numpy(float);y=b[col].to_numpy(float)
                    ok=np.allclose(x,y,atol=1e-8,rtol=1e-8,equal_nan=True)
                    mask=np.isfinite(x)&np.isfinite(y)
                    if mask.any(): maxdiff=max(maxdiff,float(np.max(abs(x[mask]-y[mask]))))
                else: ok=a[col].fillna('').astype(str).equals(b[col].fillna('').astype(str))
                if not ok: problems.append(col)
                count+=1
        rows.append(dict(file=name,passed=not problems,detail='; '.join(problems) if problems else f'{len(a)} rows; {count} fields checked',max_abs_difference=maxdiff))
    for name in ['Figure1_model_architecture_revised','Figure2_dynamic_responses','Figure3_external_checks','Figure_4_COMET','Figure5_sensitivity','Figure_S1_calibration_equivalent']:
        for ext in ('png','svg'):
            p=figures/f'{name}.{ext}'; rows.append(dict(file=p.name,passed=p.exists() and p.stat().st_size>1000,detail='Asset generated (existence check)',max_abs_difference=np.nan))
    return pd.DataFrame(rows)
