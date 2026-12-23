"""Daily weather forecasts through the core decompositions, one cell at a time.

Each station is one daily series, fitted once per context length ``L``.
Every regression is a one-step forecaster -- the three margins, every chain
factor, every pair direction -- and every value at a fitted row is
prequential: read off the forecast issued from the rows before it, on the
verification clock. So a single fit of the whole series yields the test
period's log densities (:meth:`~npcc.RosenblattMixture.fitted_logpdf`), and
draws at a test issue come from the same forecasts under
:func:`~npcc.forecast_at`.

The copula arms share the margins. The chain-rule and vine mixtures hold
``k`` members each; their first members, the chain along the first drawn
order and the vine on the structure Dissmann's algorithm selects, are arms of
their own, and the independence copula is the reference. Structures are
selected on the training rows verified before the first test issue, so
nothing is chosen with the test period in view.

Every arm has a log score at every test issue. Draws, which cost a cascade
of forecasts each, are taken for the two mixtures and the reference only,
at every ``draw_stride``-th test day, under common random numbers: for a
given station, day and draw, every arm inverts the same uniforms and both
mixtures the same member, so a paired difference of draw scores carries
little of the draws' own noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from pyvinecopulib.core.extend import to_numpy

from npcc import (
  FitControlsRosenblattBicop,
  QuantileTableConfig,
  RosenblattMixture,
  RosenblattVinecop,
  create_backend,
  forecast_at,
)
from npcc.experiments.application.derived import derive
from npcc.experiments.application.series import DERIVED, MODELED
from npcc.experiments.scores import crps_quantiles
from npcc.experiments.study.runner import _draw_structures

if TYPE_CHECKING:
  from npcc.core.controls import Transform
  from npcc.experiments.application.config import ApplicationConfig
  from npcc.experiments.application.series import DailySeries
  from npcc.experiments.study._timing import StepTimer

#: Every regression's read-out of its quantile table: the default, which the
#: simulation study reads every table with too.
_READ_OUT = QuantileTableConfig()
#: The levels of every test issue's marginal quantile table.
LEVELS = np.arange(1, 200) / 200
#: Each modeled variable's margin: its transform and its unit relative to
#: the model scale, 100 for a percentage modeled as a fraction.
_RESPONSES: tuple[tuple[Transform, float], ...] = (
  ("identity", 1.0),
  ("logit", 100.0),
  ("identity", 1.0),
)
_EPS = 1e-6
#: The number of modeled variables, the width of every array below.
_D = len(MODELED)
#: The copula arms, the vine mixture first: it is the paired reference.
ARMS = ("vine-mixture", "vine", "chain-mixture", "chain", "independence")
#: The arms drawn from; the single members have their log score only.
SAMPLED = ("vine-mixture", "chain-mixture", "independence")
#: How far inside the unit interval a common uniform is kept.
_LEVEL_EPS = 1e-10


def _torch(values: np.ndarray, device: str | torch.device) -> torch.Tensor:
  return torch.as_tensor(values, dtype=torch.float64, device=device)


@dataclass(frozen=True)
class Margins:
  """The three margins' prequential values at every row of a series.

  Attributes
  ----------
  pits : numpy.ndarray, shape (T, 3)
      PITs, NaN where a margin has no forecast.
  logpdf : numpy.ndarray, shape (T, 3)
      Log densities in the variables' own units.
  quantiles : numpy.ndarray, shape (n_test, len(LEVELS), 3)
      Each test issue's quantiles at :data:`LEVELS`, in the variables'
      units.
  """

  pits: np.ndarray
  logpdf: np.ndarray
  quantiles: np.ndarray


@torch.inference_mode()
def fit_margins(series: DailySeries, device: str, timer: StepTimer) -> Margins:
  """Fit the three margins once and read the test period off them.

  Parameters
  ----------
  series : DailySeries
      One station on the verification clock.
  device : str
      The device of every forecaster.
  timer : StepTimer
      Receives a fit and a quantile step per variable.

  Returns
  -------
  Margins
      PITs and log densities at every row, quantiles at the test rows.

  Raises
  ------
  ValueError
      If a test row lacks a finite PIT, log density or quantile.
  """
  cfg = series.cfg
  x = _torch(series.features(), device)
  tests = np.flatnonzero(series.test)
  n = len(series.issue)
  pits = np.full((n, _D), np.nan)
  logpdf = np.full_like(pits, np.nan)
  quantiles = np.full((len(tests), len(LEVELS), _D), np.nan)
  rows = torch.as_tensor(tests).repeat_interleave(len(LEVELS))
  grid = _torch(np.tile(LEVELS, len(tests)), device)
  for j, (transform, scale) in enumerate(_RESPONSES):
    margin = create_backend(
      cfg.backend,
      transform=transform,
      quantile_table_config=_READ_OUT,
      eps=_EPS,
      device=device,
      batch_size=cfg.batch_size,
      backend_kwargs=cfg.backend_kwargs(series.context_length),
    )
    y = _torch(series.y[:, j] / scale, device)
    with timer.step("margin_fit", variable=j, regressions=1):
      margin.fit(y, x=x)
      pits[:, j] = to_numpy(margin.fitted_cdf())
      logpdf[:, j] = to_numpy(margin.fitted_logpdf()) - np.log(scale)
    with timer.step("margin_quantiles", variable=j), forecast_at(rows):
      q = margin.icdf(grid, x=x[rows])
    quantiles[..., j] = to_numpy(q).reshape(len(tests), -1) * scale
  if (
    not np.isfinite(pits[tests]).all()
    or not np.isfinite(logpdf[tests]).all()
    or not np.isfinite(quantiles).all()
  ):
    raise ValueError(
      "Test PITs, log densities and quantiles must be finite; check the "
      "warm-up with the preflight stage"
    )
  return Margins(pits=pits, logpdf=logpdf, quantiles=quantiles)


def marginal_rows(
  series: DailySeries, margins: Margins
) -> list[dict[str, object]]:
  """Each test issue's PIT, log density and CRPS, per modeled variable.

  Parameters
  ----------
  series : DailySeries
      The station.
  margins : Margins
      Its fitted margins.

  Returns
  -------
  list of dict
      One row per test issue and variable.
  """
  tests = np.flatnonzero(series.test)
  rows: list[dict[str, object]] = []
  for j, name in enumerate(MODELED):
    crps = crps_quantiles(series.y[tests, j], margins.quantiles[..., j], LEVELS)
    for k, i in enumerate(tests):
      rows.append(
        {
          "station": series.station,
          "context_length": series.context_length,
          "issue": series.issue[i],
          "variable": name,
          "pit": margins.pits[i, j],
          "logpdf": margins.logpdf[i, j],
          "crps": crps[k],
        }
      )
  return rows


def copula_controls(
  cfg: ApplicationConfig, context_length: int, device: str
) -> FitControlsRosenblattBicop:
  """The settings every chain factor and pair direction is built from.

  They are the simulation study's copula controls in its forecasting cells:
  the probit response, the configured feature transform, the default
  read-out of every quantile table and the same ``eps``.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings, which name the backend and the feature transform.
  context_length : int
      ``L``, every forecaster's window.
  device : str
      The device of every forecaster.

  Returns
  -------
  FitControlsRosenblattBicop
      One-step forecasters, without a Sinkhorn projection, which a
      prequential density cannot carry.
  """
  return FitControlsRosenblattBicop(
    backend=cfg.backend,
    backend_kwargs=cfg.backend_kwargs(context_length),
    transform="probit",
    feature_transform=cfg.feature_transform,
    eps=_EPS,
    device=device,
    batch_size=cfg.batch_size,
    quantile_table_config=_READ_OUT,
    sinkhorn_iters=None,
  )


def copula_data(pits: np.ndarray) -> np.ndarray:
  """The copula's data: the PITs, a gap in every column where one is missing.

  Parameters
  ----------
  pits : numpy.ndarray, shape (T, d)
      Prequential marginal PITs, NaN where a margin has none.

  Returns
  -------
  numpy.ndarray, shape (T, d)
      The PITs, kept inside the unit interval, with incomplete rows all NaN.
  """
  u = np.clip(pits, 1e-10, 1 - 1e-10)
  u[~np.isfinite(pits).all(1)] = np.nan
  return u


def fit_mixtures(
  series: DailySeries, u: np.ndarray, device: str, timer: StepTimer
) -> dict[str, RosenblattMixture]:
  """Fit both mixtures on the whole series, once.

  Parameters
  ----------
  series : DailySeries
      The station.
  u : numpy.ndarray, shape (T, d)
      The copula data, from :func:`copula_data`.
  device : str
      The device of every forecaster.
  timer : StepTimer
      Receives the structure selection and each mixture's fit.

  Returns
  -------
  dict
      The chain-rule mixture under ``"chain-mixture"`` and the vine mixture
      under ``"vine-mixture"``, each with its prequential log densities
      computed. The vine mixture holds ``k`` distinct structures, Dissmann's
      first, or every vine when fewer exist; all are drawn from the training
      rows.
  """
  cfg = series.cfg
  controls = copula_controls(cfg, series.context_length, device)
  data = _torch(u, device)
  x = _torch(series.features(), device)
  train = data[torch.as_tensor(series.training_rows())]
  # Drawn as S3 draws them: distinct structures, all of them when fewer
  # than k exist, as at d = 3.
  structures = _draw_structures(train, cfg.k, cfg.base_seed, timer, cfg.backend)
  vines = [RosenblattVinecop(None, s, device=device) for s in structures]
  mixtures = {
    "chain-mixture": RosenblattMixture(
      d=_D,
      decomposition="chain",
      k=cfg.k,
      seed=cfg.base_seed,
      device=device,
    ),
    "vine-mixture": RosenblattMixture(vines),
  }
  for name, mixture in mixtures.items():
    with timer.step(
      "copula_fit", decomposition=name.removesuffix("-mixture"), k=cfg.k
    ):
      mixture.fit(data, controls, x=x)
      mixture.fitted_logpdf()
  return mixtures


def copula_logs(
  mixtures: dict[str, RosenblattMixture],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
  """Every fitted arm's prequential copula log density, by row.

  Parameters
  ----------
  mixtures : dict
      The fitted mixtures, from :func:`fit_mixtures`.

  Returns
  -------
  logs : dict
      Each mixture's log density, and its first member's under the name
      without ``-mixture``.
  members : dict
      Each mixture's members' log densities, shape ``(k, T)``.
  """
  logs, members = {}, {}
  for name, mixture in mixtures.items():
    member = torch.stack([m.fitted_logpdf() for m in mixture.members])
    members[name] = to_numpy(member)
    logs[name] = to_numpy(mixture.fitted_logpdf())
    logs[name.removesuffix("-mixture")] = members[name][0]
  return logs, members


def scored_issues(series: DailySeries) -> np.ndarray:
  """The test rows the draw scores are read at.

  The first test issue's day and every ``draw_stride``-th day after it, by
  the calendar, so a missing day does not shift the days after it and every
  context length scores the same days.

  Parameters
  ----------
  series : DailySeries
      The station.

  Returns
  -------
  numpy.ndarray of int
      Row indices into ``series``, increasing.
  """
  tests = np.flatnonzero(series.test)
  day = series.issue[tests].astype("datetime64[D]").astype(np.int64)
  return tests[(day - day[0]) % series.cfg.draw_stride == 0]


def common_uniforms(
  series: DailySeries, rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """The random numbers every arm draws from at the given issues.

  A day's numbers come from a generator seeded with the base seed, the
  station and the issue's day, so they are the same for every arm and
  every context length, and do not depend on which other days are drawn.

  Parameters
  ----------
  series : DailySeries
      The station.
  rows : numpy.ndarray of int
      The issues' rows.

  Returns
  -------
  members : numpy.ndarray of int, shape (n, n_draws)
      Each draw's mixture member, uniform on ``0, ..., k - 1``.
  levels : numpy.ndarray, shape (n, n_draws, 3)
      Each draw's independent uniforms, the input of an inverse Rosenblatt
      transform, kept ``1e-10`` inside the unit interval.
  """
  cfg = series.cfg
  m = cfg.n_draws
  members = np.empty((len(rows), m), dtype=np.int64)
  levels = np.empty((len(rows), m, _D))
  days = series.issue[rows].astype("datetime64[D]").astype(np.int64)
  for i, day in enumerate(days):
    rng = np.random.default_rng([cfg.base_seed, series.station, int(day)])
    members[i] = rng.integers(cfg.k, size=m)
    levels[i] = rng.random((m, _D))
  return members, np.clip(levels, _LEVEL_EPS, 1.0 - _LEVEL_EPS)


def _invert(
  mixture: RosenblattMixture,
  members: np.ndarray,
  levels: np.ndarray,
  rows: torch.Tensor,
  x: torch.Tensor,
) -> np.ndarray:
  """Each point's inverse Rosenblatt transform under its own member."""
  out = np.empty_like(levels)
  for j, member in enumerate(mixture.members):
    pick = np.flatnonzero(members == j)
    if not len(pick):
      continue
    # Each point forecasts its own issue's row.
    at = rows[torch.as_tensor(pick)]
    with forecast_at(at):
      u = member.inverse_rosenblatt(_torch(levels[pick], x.device), x=x[at])
    out[pick] = to_numpy(u)
  return out


@torch.inference_mode()
def simulate(
  series: DailySeries,
  mixtures: dict[str, RosenblattMixture],
  rows: np.ndarray,
  device: str,
  timer: StepTimer,
) -> dict[str, np.ndarray]:
  """Draw ``n_draws`` copula scenarios at the given issues, per sampled arm.

  The arms share their random numbers (:func:`common_uniforms`): the
  independence arm's draws are the uniforms themselves, and each mixture's
  draw is its chosen member's inverse Rosenblatt transform of them, read
  inside :func:`~npcc.forecast_at` from its issue's own one-step forecasts.

  Parameters
  ----------
  series : DailySeries
      The station.
  mixtures : dict
      The fitted mixtures, from :func:`fit_mixtures`.
  rows : numpy.ndarray of int
      The issues' rows, from :func:`scored_issues`.
  device : str
      The device of every forecaster.
  timer : StepTimer
      Receives one sampling step per mixture.

  Returns
  -------
  dict
      Uniform draws of shape ``(len(rows), n_draws, 3)`` per arm of
      :data:`SAMPLED`.

  Raises
  ------
  ValueError
      If a mixture draws outside the unit cube.
  """
  cfg = series.cfg
  m = cfg.n_draws
  x = _torch(series.features(), device)
  members, levels = common_uniforms(series, rows)
  out = {"independence": levels}
  # A block of issues per call keeps the cascade's tables bounded.
  block = max(1, 4096 // m)
  for name in SAMPLED[:-1]:
    draws = np.empty_like(levels)
    with timer.step("sample", decomposition=name.removesuffix("-mixture")):
      for start in range(0, len(rows), block):
        span = slice(start, start + block)
        at = torch.as_tensor(rows[span]).repeat_interleave(m)
        draws[span] = _invert(
          mixtures[name],
          members[span].reshape(-1),
          levels[span].reshape(-1, _D),
          at,
          x,
        ).reshape(-1, m, _D)
    if not ((draws >= 0) & (draws <= 1)).all():
      raise ValueError(f"The {name} arm must draw in the unit cube")
    out[name] = draws
  return out


def inverse_margins(uniforms: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
  """Copula draws mapped to every variable's scale.

  Draw ``s`` of issue ``i`` in modeled variable ``j`` is the linear
  interpolation of ``(LEVELS, quantiles[i, :, j])`` at ``uniforms[i, s, j]``;
  a level below the first or above the last takes the end quantile. The
  derived variables are computed from each draw of the modeled ones.

  Parameters
  ----------
  uniforms : numpy.ndarray, shape (n, m, 3)
      Draws from the copula, in ``[0, 1]``.
  quantiles : numpy.ndarray, shape (n, len(LEVELS), 3)
      Each issue's marginal quantiles, nondecreasing along the level axis.

  Returns
  -------
  numpy.ndarray, shape (n, m, 5)
      The draws, modeled variables then derived ones.
  """
  measured = np.empty_like(uniforms, dtype=np.float64)
  for j in range(uniforms.shape[2]):
    for i in range(uniforms.shape[0]):
      measured[i, :, j] = np.interp(
        uniforms[i, :, j], LEVELS, quantiles[i, :, j]
      )
  return np.concatenate([measured, derive(measured, MODELED, DERIVED)], axis=-1)
