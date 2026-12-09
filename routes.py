from dataclasses import dataclass

@dataclass(frozen=True)
class RouteEffect:
  ''' Parent class for route-induced biomarker effects. BEC rate changes are expressed per day. '''

  be_marrow_release_delta: float = 0.0    # [/day] change in marrow-to-blood eosinophil release rate
  be_tissue_recruitment_delta: float = 0.0       # [/day] change in rate of recruitment of BEs into tissue
  be_depletion_delta: float = 0.0     # [/day] additional circulating eosinophil depletion rate
  feno_drive_delta: float = 0.0             # relative change in FeNO drive
  exposure_retention: float = 1.            # fraction of the previous day's route exposure retained
  trigger_exposure: float = 1.              # increase in latent route exposure produced by one trigger

@dataclass(frozen=True)
class Benralizumab(RouteEffect):
  be_depletion_delta: float = 5.938299459680069
  exposure_retention: float = 0.956265989496255
  trigger_exposure: float = 10.002893864323115

@dataclass(frozen=True)
class Mepolizumab(RouteEffect):
  be_marrow_release_delta: float = -0.33288562256432974
  exposure_retention: float = 0.9641759979424951
  trigger_exposure: float = 6.394974840707311

@dataclass(frozen=True)
class Depemokimab(RouteEffect):
  be_marrow_release_delta: float = -0.32088618478904174
  exposure_retention: float = 0.9856631986401876
  trigger_exposure: float = 48.56086501464417
  
@dataclass(frozen=True)
class Dupilumab(RouteEffect):
  be_tissue_recruitment_delta: float = -0.13711702122087846
  feno_drive_delta: float = -0.5437043612160479
  exposure_retention: float = 0.9590615737072732

@dataclass(frozen=True)
class Tezepelumab(RouteEffect):
  be_marrow_release_delta: float = -0.199520
  feno_drive_delta: float = -0.406612
  exposure_retention: float = 0.973693
  trigger_exposure: float = 3.011026

@dataclass(frozen=True)
class OCS(RouteEffect):
  be_marrow_release_delta: float = -0.2962383561668417
  feno_drive_delta: float = -0.4520461593172392
  exposure_retention: float = 0.05
  trigger_exposure: float = 5.0
  


@dataclass(frozen=True)
class ICS(RouteEffect):
    dose_category: str = "high"

    def __post_init__(self):

        parameters = {
            "low": {
                "be_marrow_release_delta": -0.10945311515135535,
                "feno_drive_delta": -0.8189307493741794,
                "exposure_retention": 0.05,
                "trigger_exposure": 1.0,
            },
            "medium": {
                "be_marrow_release_delta": -0.18882078507889075,
                "feno_drive_delta": -0.9738635938503755,
                "exposure_retention": 0.05,
                "trigger_exposure": 1.0,
            },
            "high": {
                "be_marrow_release_delta": -0.3574107717564718,
                "feno_drive_delta": -0.9738635938503755,
                "exposure_retention": 0.05,
                "trigger_exposure": 1.0,
            },
        }

        if self.dose_category not in parameters:
            raise ValueError(
                f"Unknown ICS dose category: {self.dose_category}"
            )

        for name, value in parameters[self.dose_category].items():
            object.__setattr__(self, name, value)
