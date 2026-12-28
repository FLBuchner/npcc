"""The paper's names for the processes, the learners and the estimators.

``figures.py`` and ``tables.py`` read them here, so that a name changes in
both at once. The keys are those of npcc's summary tables, except for the
estimators, whose arms carry their training (``vine-folds10-onedir``).
"""

from __future__ import annotations

#: The processes of the i.i.d. simulations.
PROCESSES: dict[str, str] = {
  "mixture": "Mixture",
  "vine": "Simplified vine",
  "nsvine": "Non-simplified vine",
}

#: The process of the design whose copula does not vary with the covariates.
CONSTANT_PROCESS: dict[str, str] = {"cvine": "Constant dependence"}

#: The tabular learners.
LEARNERS: dict[str, str] = {
  "tabpfn-quantiles": "TabPFN-3",
  "tabicl": "TabICLv2",
  "nori": "Nori",
}

#: The time series learners.
SERIES_LEARNERS: dict[str, str] = {
  "timesfm": "TimesFM-3",
  "tsicl": "TS-ICL v2",
  "timestral": "Timestral",
}

#: The estimators, as a legend names them.
ESTIMATORS: dict[str, str] = {
  "chain": "chain rule",
  "onedir": "one-direction vine",
  "orders": "RCBicop vine",
  "averaged": "pair-averaged vine",
  "constant-vine": "constant vine",
  "constant-gaussian": "constant Gaussian",
  "constant-tll-vine": "nonparametric vine",
  "recal": "independence, corrected margins",
  "independence": "independence",
  "chain-noz": "chain rule without covariates",
  "independence-uncorrected": "independence, uncorrected margins",
}
