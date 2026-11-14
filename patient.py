from dataclasses import dataclass, field

@dataclass
class Patient:
  ''' class for individual patient data '''
  bec_untreated_equilibrium: float = 100.               # [cells/µL], underlying equilibrium BEC in the absence of active treatment or environmental perturbation
  feno_untreated_equilibrium: float = 20.                # [ppb], underlying equilibrium FeNO in the absence of active treatment or environmental perturbation

  # baseline physiological rate constants [/day]
  be_tissue_recruitment_baseline: float = 0.303                                     # [/day] blood -> tissue recruitment
  be_death_baseline: float = 0.076                                              # [/day] natural blood eosinophil loss

  feno_response_rate: float = 0.2717794478717256      # [/day], literature-derived from FENOtype FeNO response half-lives

  # Route-induced changes in rate constants [/day]
  be_marrow_release_delta: float = 0  
  be_tissue_recruitment_delta: float = 0 
  be_depletion_delta: float = 0     
  feno_drive_delta: float = 0.0 

  cur_bec: float = 100.                      # [cells/µL], current BEC
  cur_feno: float = 20.                      # [ppb], current FeNO

  route_activities: dict[str, float] = field(init=False, default_factory=dict)
  route_exposures: dict[str, float] = field(init=False, default_factory=dict)

  @property
  def be_marrow_release_baseline(self):
    ''' [/day] marrow -> blood release coefficient, ensures zero net BEC change at the untreated equilibrium '''
    return self.be_tissue_recruitment_baseline + self.be_death_baseline

  def init_routes(self, route_names):
    self.route_activities = {
        route_name: 0.0
        for route_name in route_names
    }

    self.route_exposures = {
        route_name: 0.0
        for route_name in route_names
    }

  def reset_route_deltas(self):
    ''' Reset route-induced changes before recalculating the current day. '''
    self.be_marrow_release_delta = 0.
    self.be_tissue_recruitment_delta = 0.
    self.be_depletion_delta = 0.
    self.feno_drive_delta = 0.

@dataclass
class Cohort:
  ''' Group of patients to be evaluated '''
  patients: list[Patient]

  @property
  def becs(self):
    return [patient.cur_bec for patient in self.patients]

  @property
  def fenos(self):
    return [patient.cur_feno for patient in self.patients]

  @property
  def be_marrow_release_rates(self):
    return [patient.be_marrow_release_baseline + patient.be_marrow_release_delta for patient in self.patients]

  @property
  def be_tissue_recruitment_rates(self):
    return [patient.be_tissue_recruitment_baseline + patient.be_tissue_recruitment_delta for patient in self.patients]

  @property
  def be_natural_death_rates(self):
    return [patient.be_death_baseline for patient in self.patients]

  @property
  def be_route_depletion_rates(self): 
    return [patient.be_depletion_delta for patient in self.patients]
