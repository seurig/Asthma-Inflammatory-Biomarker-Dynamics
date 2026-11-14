from dataclasses import dataclass
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from routes import RouteEffect
from patient import Cohort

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

def TimeStep(cohort: Cohort, route_effect_list: list[RouteEffect], triggered_routes: list[str] | None = None) -> None:
  ''' Moves forward simulation one day '''

  # input housekeeping
  if triggered_routes is None:
        triggered_routes = []

  route_effect_dict = {
        type(route_effect).__name__: route_effect
        for route_effect in route_effect_list
    }

  for patient in cohort.patients:

    # calculate route-induced rate changes
    patient.reset_route_deltas()

    for route_key, previous_exposure in patient.route_exposures.items():

      # decay route exposure
      route_effect = route_effect_dict[route_key]
      current_exposure = previous_exposure * route_effect.exposure_retention

      # increase route exposure if triggered
      if route_key in triggered_routes:
        current_exposure += route_effect.trigger_exposure
      patient.route_exposures[route_key] = current_exposure

      # calculate new activity
      current_activity = 1 - np.exp(-current_exposure)
      patient.route_activities[route_key] = current_activity
      
      # route activity calculations
      patient.be_marrow_release_delta += route_effect.be_marrow_release_delta * current_activity
      patient.be_tissue_recruitment_delta += route_effect.be_tissue_recruitment_delta * current_activity
      patient.be_depletion_delta += route_effect.be_depletion_delta * current_activity
      patient.feno_drive_delta += route_effect.feno_drive_delta * current_activity

    # combine baseline physiological rates with route-induced changes
    be_marrow_release_rate = patient.be_marrow_release_baseline + patient.be_marrow_release_delta
    be_tissue_recruitment_rate = patient.be_tissue_recruitment_baseline + patient.be_tissue_recruitment_delta
    feno_drive = 1.0 + patient.feno_drive_delta

    # sanity checks
    assert be_marrow_release_rate >= 0
    assert be_tissue_recruitment_rate >= 0
    assert patient.be_death_baseline >= 0
    assert patient.be_depletion_delta >= 0
    assert feno_drive >= 0

    be_loss_rate =  be_tissue_recruitment_rate + patient.be_death_baseline + patient.be_depletion_delta
    feno_target = patient.feno_untreated_equilibrium * feno_drive

    # BEC update
    patient.cur_bec = calculate_next_bec(be_marrow_release_rate, be_loss_rate, patient.bec_untreated_equilibrium, patient.cur_bec)
    patient.cur_feno = calculate_next_feno(feno_target, patient.feno_response_rate, patient.cur_feno)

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
