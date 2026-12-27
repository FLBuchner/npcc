"""The S3 truth: a seasonal, regime-switching daily series with a forecast.

Day ``t = 0, 1, ...`` has the annual phase ``a_t = (t / 365.25) mod 1``.
Variable ``j`` of the ``d``-variate series is

``Y_{t,j} = m_j(t) + s_j(t) Z_{t,j}``,

* ``m_j(t) = beta_j cos(2 pi (a_t - phi_j))``, ``beta_j ~ Unif[1, 3]``;
* ``s_j(t) = exp(g_j cos(2 pi (a_t - psi_j)))``, ``g_j ~ Unif[0.1, 0.5]``;
* ``Z_{t,j} = r_j Z_{t-1,j} + k_j G_{t,j} + w_j eta_{t,j}``, ``Z_{-1,j} = 0``,
  with ``r_j ~ Unif[0.4, 0.8]``, ``k_j^2 = q (1 - r_j^2)`` and
  ``w_j^2 = (1 - q)(1 - r_j^2)`` (``q`` is ``forecast_share``, default
  0.5), so ``Z`` has unit variance once stationary;
* ``G_{t,j} ~ N(0, 1)`` independent: the part of day ``t``'s anomaly a
  forecaster can see;
* ``eta_{t,j} = Phi^{-1}(V_{t,j})``, where ``V_t`` follows a D-vine copula on
  ``(1, ..., d)`` whose pairs are Clayton or Gumbel (one draw per edge,
  unrotated), with Kendall's tau
  ``tau_e(t) = kappa_{S_t} tbar(a_t) decay^(tree - 1)``,
  ``tbar(a) = tau_lo + (tau_hi - tau_lo)(1 + cos(2 pi (a - rho)))/2``,
  ``rho ~ Unif[0, 1]``, defaults ``tau_lo = 0.2``, ``tau_hi = 0.7``,
  ``decay = 0.7`` and strengths ``kappa = (0.6, 1.0)``;
* ``S_t`` is a two-state Markov chain (calm 0, strong 1) with staying
  probabilities ``(0.97, 0.93)``, started from its stationary law and never
  observed.

**Dependence by default.** The stationary law spends 70% of days in the calm
regime, so the copula's signal is mostly the calm regime's: its tree-1 tau
spans 0.12--0.42 over the year, and the strong regime's 0.2--0.7, whose top
is S1's largest tree-1 tau. A calm regime much weaker than that -- a tree-1
tau of at most 0.24, say -- leaves the copula little to estimate: the
independence copula then scores close to every estimate of it.

The covariate of day ``t`` is known one day ahead and has ``d + 1`` columns:
the forecast ``X_{t,j} = m_j(t) + s_j(t) k_j G_{t,j}``, which sees the new
anomaly but neither the persistence ``r_j Z_{t-1,j}`` nor the innovation, and
the phase ``a_t``.

**One-step law.** Given the past ``F_{t-1} = (y_{<t}, x_{<=t})``, ``Y_t`` has
normal margins with mean ``m_j(t) + s_j(t)(r_j Z_{t-1,j} + k_j G_{t,j})`` and
standard deviation ``s_j(t) w_j`` (``Z_{t-1}`` and ``G_t`` are read off
``y_{t-1}`` and ``x_t``), and the copula
``sum_k P(S_t = k | F_{t-1}) c_k(. ; a_t)``. The regime probabilities come
from the Hamilton filter: the innovations' PITs ``v_s`` are known for
``s < t``, ``P(S_s = k | F_s)`` is proportional to
``P(S_s = k | F_{s-1}) c_k(v_s; a_s)``, and one transition step predicts the
next day. The margins do not depend on the regime and cancel from the
update, so the filter and hence the one-step density are exact.

**Given the covariates alone.** The true PITs ``U_t = F(Y_t | F_{t-1})``
are the innovations' PITs ``V_t``, since the margins do not depend on the
regime. The regime is drawn independently of the covariates and starts
from its stationary law, so it has that law on every day whatever the
covariates are: given ``x_t`` alone, ``U_t`` has the copula
``sum_k pi_k c_k(. ; a_t)``, ``pi`` the stationary law
(:meth:`OneStepLaw.copula_given_covariates`). A copula estimator that
conditions on the covariates and not on the series' past can at best reach
it; the expected log ratio of the one-step copula to it is the information
the past holds about ``U_t`` beyond ``x_t``, never negative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pyvinecopulib as pv
import torch
from scipy import special

from npcc.experiments.dgps import _rvine
from npcc.experiments.dgps._pairs import bicop_and_sign, tau_to_parameter
from npcc.experiments.dgps.margins import as_numpy, clip_open

#: Days per year of the annual cycle.
PERIOD: float = 365.25

#: The default training length: four 365-day years.
TRAIN_DAYS: int = 4 * 365

#: The default test length: one 365-day year.
TEST_DAYS: int = 365

#: The pair families of the innovation copula.
SERIES_FAMILIES: tuple[str, ...] = ("clayton", "gumbel")

_HALF_LOG_2PI: float = 0.5 * math.log(2.0 * math.pi)


def phase(days: np.ndarray) -> np.ndarray:
  """The annual phase ``(t / 365.25) mod 1`` of day indices ``t``.

  Parameters
  ----------
  days : numpy.ndarray
      Day indices.

  Returns
  -------
  numpy.ndarray
      Phases in ``[0, 1)``, the shape of ``days``.
  """
  return np.mod(np.asarray(days, dtype=np.float64) / PERIOD, 1.0)


class SeasonalRegimeSeries:
  """One drawn S3 truth; see the module docstring for the model.

  Parameters
  ----------
  level_amplitude, level_phase : tuple of float
      ``beta_j`` and ``phi_j``.
  scale_amplitude, scale_phase : tuple of float
      ``g_j`` and ``psi_j``.
  ar : tuple of float
      ``r_j``.
  forecast_share : float
      ``q`` in ``(0, 1)``.
  families : tuple of str
      The D-vine's pair families, tree by tree, edge by edge.
  tau_lo, tau_hi, tau_phase : float
      ``tau_lo``, ``tau_hi`` and ``rho`` of the seasonal tau.
  tree_decay : float
      The factor per tree.
  strengths : tuple of float
      ``kappa`` per regime.
  stay : tuple of float
      ``P(S_t = k | S_{t-1} = k)`` per regime.
  name : str, default "S3"
      The truth's label.
  """

  def __init__(
    self,
    *,
    level_amplitude: tuple[float, ...],
    level_phase: tuple[float, ...],
    scale_amplitude: tuple[float, ...],
    scale_phase: tuple[float, ...],
    ar: tuple[float, ...],
    forecast_share: float,
    families: tuple[tuple[str, ...], ...],
    tau_lo: float,
    tau_hi: float,
    tau_phase: float,
    tree_decay: float,
    strengths: tuple[float, float],
    stay: tuple[float, float],
    name: str = "S3",
  ) -> None:
    d = len(ar)
    if d < 2:
      raise ValueError(f"SeasonalRegimeSeries: d must be >= 2; got {d}")
    if not 0.0 < forecast_share < 1.0:
      raise ValueError(
        "SeasonalRegimeSeries: forecast_share must lie in (0, 1); got "
        f"{forecast_share}"
      )
    for p in stay:
      if not 0.0 < p < 1.0:
        raise ValueError(
          f"SeasonalRegimeSeries: stay must lie in (0, 1); got {stay}"
        )
    self.name = name
    self.d = d
    self.p = d + 1
    self.level_amplitude = np.asarray(level_amplitude)
    self.level_phase = np.asarray(level_phase)
    self.scale_amplitude = np.asarray(scale_amplitude)
    self.scale_phase = np.asarray(scale_phase)
    self.ar = np.asarray(ar)
    self.forecast_share = forecast_share
    self.families = families
    self.tau_lo, self.tau_hi, self.tau_phase = tau_lo, tau_hi, tau_phase
    self.tree_decay = tree_decay
    self.strengths = np.asarray(strengths, dtype=np.float64)
    self.stay = np.asarray(stay, dtype=np.float64)
    resid = 1.0 - self.ar**2
    self.forecast_coef = np.sqrt(forecast_share * resid)
    self.innovation_coef = np.sqrt((1.0 - forecast_share) * resid)
    self.structure = pv.DVineStructure(order=list(range(1, d + 1)))
    self._pairs = [[bicop_and_sign(f, 0)[0] for f in row] for row in families]
    p01, p10 = 1.0 - self.stay[0], 1.0 - self.stay[1]
    self.transition = np.array([[self.stay[0], p01], [p10, self.stay[1]]])
    self.stationary = np.array([p10, p01]) / (p01 + p10)

  # -- deterministic pieces -------------------------------------------------

  def level(self, days: np.ndarray) -> np.ndarray:
    """``m_j(t)``, ``(T, d)``.

    Parameters
    ----------
    days : numpy.ndarray
        Day indices, ``(T,)``.

    Returns
    -------
    numpy.ndarray
        ``(T, d)``.
    """
    a = phase(days)[:, None]
    return self.level_amplitude * np.cos(2.0 * math.pi * (a - self.level_phase))

  def scale(self, days: np.ndarray) -> np.ndarray:
    """``s_j(t)``, ``(T, d)``.

    Parameters
    ----------
    days : numpy.ndarray
        Day indices, ``(T,)``.

    Returns
    -------
    numpy.ndarray
        ``(T, d)``.
    """
    a = phase(days)[:, None]
    return np.exp(
      self.scale_amplitude * np.cos(2.0 * math.pi * (a - self.scale_phase))
    )

  def seasonal_tau(self, days: np.ndarray) -> np.ndarray:
    """``tbar(a_t)``, the tree-1 tau in the strong regime, ``(T,)``.

    Parameters
    ----------
    days : numpy.ndarray
        Day indices, ``(T,)``.

    Returns
    -------
    numpy.ndarray
        ``(T,)``.
    """
    a = phase(days)
    wave = 0.5 * (1.0 + np.cos(2.0 * math.pi * (a - self.tau_phase)))
    return self.tau_lo + (self.tau_hi - self.tau_lo) * wave

  def _parameter_fn(
    self, days: np.ndarray, regime: np.ndarray
  ) -> _rvine.ParameterFn:
    base = self.strengths[regime] * self.seasonal_tau(days)

    def parameters(tree: int, edge: int, u_cond: np.ndarray) -> np.ndarray:
      del u_cond
      tau = base * self.tree_decay**tree
      return tau_to_parameter(self.families[tree][edge], tau).reshape(-1, 1)

    return parameters

  def innovation_logpdf(
    self, v: np.ndarray, days: np.ndarray, regime: int
  ) -> np.ndarray:
    """``log c_k(v_t; a_t)``, the innovation copula in regime ``k``.

    Parameters
    ----------
    v : numpy.ndarray
        Innovation PITs, ``(T, d)``.
    days : numpy.ndarray
        Their day indices, ``(T,)``.
    regime : int
        ``k``, 0 or 1.

    Returns
    -------
    numpy.ndarray
        ``(T,)``.
    """
    regimes = np.full(len(days), regime, dtype=np.int64)
    out, _ = _rvine.logpdf(
      self.structure, self._pairs, self._parameter_fn(days, regimes), v
    )
    return out

  # -- simulation -----------------------------------------------------------

  def simulate(
    self, n_days: int, generator: torch.Generator
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate days ``0, ..., n_days - 1``.

    Parameters
    ----------
    n_days : int
        The series length ``T``; :data:`TRAIN_DAYS` + :data:`TEST_DAYS` is
        the plan's default.
    generator : torch.Generator
        The source of randomness: the regime uniforms, then the forecast
        anomalies ``G``, then the innovation uniforms.

    Returns
    -------
    tuple of torch.Tensor
        ``y`` of shape ``(T, d)`` and ``x`` of shape ``(T, d + 1)``; row
        ``t`` of ``x`` is known at the end of day ``t - 1``.
    """
    y, x, _ = self._simulate(n_days, generator)
    return y, x

  def _simulate(
    self, n_days: int, generator: torch.Generator
  ) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    d = self.d
    days = np.arange(n_days)
    r = torch.rand(n_days, generator=generator, dtype=torch.float64).numpy()
    g = torch.randn((n_days, d), generator=generator, dtype=torch.float64)
    g = g.numpy()
    w = torch.rand((n_days, d), generator=generator, dtype=torch.float64)
    w = clip_open(w.numpy())
    regime = np.empty(n_days, dtype=np.int64)
    state = int(r[0] >= self.stationary[0])
    for t in range(n_days):
      if t > 0:
        state = state if r[t] < self.stay[state] else 1 - state
      regime[t] = state
    v = _rvine.inverse_rosenblatt(
      self.structure, self._pairs, self._parameter_fn(days, regime), w
    )
    eta = special.ndtri(clip_open(v))
    shock = self.forecast_coef * g + self.innovation_coef * eta
    z = np.empty((n_days, d))
    prev = np.zeros(d)
    for t in range(n_days):
      prev = self.ar * prev + shock[t]
      z[t] = prev
    level, scale = self.level(days), self.scale(days)
    y = level + scale * z
    forecast = level + scale * self.forecast_coef * g
    x = np.column_stack([forecast, phase(days)])
    return torch.from_numpy(y), torch.from_numpy(x), regime

  # -- the one-step law -----------------------------------------------------

  def one_step_law(self, y: torch.Tensor, x: torch.Tensor) -> OneStepLaw:
    """The exact law of ``Y_t`` given ``F_{t-1}``, for every row of ``x``.

    Parameters
    ----------
    y : torch.Tensor
        The observed days ``0, ..., T - 1``, ``(T, d)``.
    x : torch.Tensor
        Their covariates, ``(T, d + 1)``, or ``(T + 1, d + 1)`` with day
        ``T``'s forecast appended, which adds the law of the unobserved
        ``Y_T``.

    Returns
    -------
    OneStepLaw
        One law per row of ``x``.
    """
    yn, xn = as_numpy(y), as_numpy(x)
    n_obs, n_law = yn.shape[0], xn.shape[0]
    if yn.ndim != 2 or yn.shape[1] != self.d:
      raise ValueError(
        f"SeasonalRegimeSeries: y must have shape (T, {self.d}); got {yn.shape}"
      )
    if xn.ndim != 2 or xn.shape[1] != self.p or n_law not in (n_obs, n_obs + 1):
      raise ValueError(
        f"SeasonalRegimeSeries: x must have shape (T, {self.p}) or "
        f"(T + 1, {self.p}) for T = {n_obs}; got {xn.shape}"
      )
    days = np.arange(n_law)
    level, scale = self.level(days), self.scale(days)
    g = (xn[:, : self.d] - level) / (scale * self.forecast_coef)
    z_obs = (yn - level[:n_obs]) / scale[:n_obs]
    z_prev = np.vstack([np.zeros((1, self.d)), z_obs])[:n_law]
    mean = level + scale * (self.ar * z_prev + self.forecast_coef * g)
    sd = scale * self.innovation_coef
    # Hamilton filter over the observed days.
    v = clip_open(special.ndtr((yn - mean[:n_obs]) / sd[:n_obs]))
    loglik = np.column_stack(
      [self.innovation_logpdf(v, days[:n_obs], k) for k in (0, 1)]
    )
    predicted = np.empty((n_law, 2))
    prior = self.stationary
    for t in range(n_law):
      predicted[t] = prior
      if t < n_obs:
        logpost = np.log(prior) + loglik[t]
        post = np.exp(logpost - special.logsumexp(logpost))
        prior = post @ self.transition
    return OneStepLaw(self, days, mean, sd, predicted)

  def one_step_logpdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``log f(y_t | y_{<t}, x_{<=t})`` for every observed day.

    Parameters
    ----------
    y : torch.Tensor
        The series, ``(T, d)``.
    x : torch.Tensor
        Its covariates, ``(T, d + 1)``.

    Returns
    -------
    torch.Tensor
        ``(T,)``.
    """
    return self.one_step_law(y, x).logpdf(y)

  def to_dict(self) -> dict[str, object]:
    """A JSON-serializable record of the truth.

    Returns
    -------
    dict
        Every parameter of the model.
    """
    return {
      "name": self.name,
      "d": self.d,
      "level_amplitude": self.level_amplitude.tolist(),
      "level_phase": self.level_phase.tolist(),
      "scale_amplitude": self.scale_amplitude.tolist(),
      "scale_phase": self.scale_phase.tolist(),
      "ar": self.ar.tolist(),
      "forecast_share": self.forecast_share,
      "families": [list(row) for row in self.families],
      "tau_lo": self.tau_lo,
      "tau_hi": self.tau_hi,
      "tau_phase": self.tau_phase,
      "tree_decay": self.tree_decay,
      "strengths": self.strengths.tolist(),
      "stay": self.stay.tolist(),
    }


@dataclass(frozen=True)
class OneStepLaw:
  """The exact one-step-ahead laws of a :class:`SeasonalRegimeSeries`.

  Row ``t`` is the law of ``Y_t`` given ``F_{t-1}``: normal margins with
  ``mean[t]`` and ``sd[t]``, and the innovation copula mixed over
  ``regime_probs[t] = P(S_t = . | F_{t-1})``.

  Attributes
  ----------
  series : SeasonalRegimeSeries
      The truth.
  days : numpy.ndarray
      The day indices, ``(T,)``.
  mean, sd : numpy.ndarray
      The margins' means and standard deviations, ``(T, d)``.
  regime_probs : numpy.ndarray
      The predicted regime probabilities, ``(T, 2)``.
  """

  series: SeasonalRegimeSeries
  days: np.ndarray
  mean: np.ndarray
  sd: np.ndarray
  regime_probs: np.ndarray

  def copula_given_covariates(self) -> OneStepLaw:
    """The same margins, the copula given the covariates alone.

    Every day's regime probabilities become the stationary law, so the
    copula of row ``t`` is ``sum_k pi_k c_k(. ; a_t)``: the law of the true
    PITs given ``x_t`` and not the series' past (see the module docstring).
    The margins are kept, so a draw is a draw of ``Y_t`` whose PITs have
    that copula; its Kendall's tau is the tau given the covariates.

    Returns
    -------
    OneStepLaw
        The laws with the stationary regime probabilities on every row.
    """
    probs = np.broadcast_to(self.series.stationary, self.regime_probs.shape)
    return replace(self, regime_probs=probs.copy())

  def _rows(self, t: int | np.ndarray | None, m: int) -> np.ndarray:
    if t is None:
      return np.arange(len(self.days))
    if isinstance(t, np.ndarray):
      if t.shape != (m,):
        raise ValueError(
          f"t must hold one day per point, ({m},); got {t.shape}"
        )
      return t.astype(np.int64)
    return np.full(m, t, dtype=np.int64)

  def copula_logpdf(
    self, u: torch.Tensor, t: int | np.ndarray | None = None
  ) -> torch.Tensor:
    """``log sum_k P(S_t = k | F_{t-1}) c_k(u; a_t)``.

    Parameters
    ----------
    u : torch.Tensor
        Copula-scale points, ``(m, d)``.
    t : int or numpy.ndarray, optional
        The day every row is evaluated at, or each row's own day, ``(m,)``;
        ``None`` evaluates row ``i`` at day ``i`` (then ``m = T``).

    Returns
    -------
    torch.Tensor
        ``(m,)``.
    """
    un = as_numpy(u)
    rows = self._rows(t, un.shape[0])
    comp = np.column_stack(
      [
        self.series.innovation_logpdf(un, self.days[rows], k)
        + np.log(self.regime_probs[rows, k])
        for k in (0, 1)
      ]
    )
    return torch.from_numpy(special.logsumexp(comp, axis=1))

  def margin_cdf(
    self, y: torch.Tensor, t: int | np.ndarray | None = None
  ) -> torch.Tensor:
    """True one-step PITs ``F_j(y_j | F_{t-1})``.

    Parameters
    ----------
    y : torch.Tensor
        Points, ``(m, d)``.
    t : int or numpy.ndarray, optional
        As in :meth:`copula_logpdf`.

    Returns
    -------
    torch.Tensor
        ``(m, d)``.
    """
    yn = as_numpy(y)
    rows = self._rows(t, yn.shape[0])
    z = (yn - self.mean[rows]) / self.sd[rows]
    return torch.from_numpy(clip_open(special.ndtr(z)))

  def margin_logpdf(
    self, y: torch.Tensor, t: int | np.ndarray | None = None
  ) -> torch.Tensor:
    """The exact one-step marginal log densities ``log f_j(y_j | F_{t-1})``.

    Parameters
    ----------
    y : torch.Tensor
        Points, ``(m, d)``.
    t : int or numpy.ndarray, optional
        As in :meth:`copula_logpdf`.

    Returns
    -------
    torch.Tensor
        ``(m, d)``.
    """
    yn = as_numpy(y)
    rows = self._rows(t, yn.shape[0])
    z = (yn - self.mean[rows]) / self.sd[rows]
    return torch.from_numpy(
      -0.5 * z * z - _HALF_LOG_2PI - np.log(self.sd[rows])
    )

  def logpdf(
    self, y: torch.Tensor, t: int | np.ndarray | None = None
  ) -> torch.Tensor:
    """``log f(y | F_{t-1})``, the exact one-step log density.

    Parameters
    ----------
    y : torch.Tensor
        Points, ``(m, d)``.
    t : int or numpy.ndarray, optional
        As in :meth:`copula_logpdf`.

    Returns
    -------
    torch.Tensor
        ``(m,)``.
    """
    marg = self.margin_logpdf(y, t).numpy().sum(axis=1)
    cop = self.copula_logpdf(self.margin_cdf(y, t), t).numpy()
    return torch.from_numpy(cop + marg)

  def sample(
    self, generator: torch.Generator, t: int | None = None, n: int = 1
  ) -> torch.Tensor:
    """Draw from the one-step law.

    Parameters
    ----------
    generator : torch.Generator
        The source of randomness: the regime uniforms, then the innovation
        uniforms.
    t : int, optional
        Draw ``n`` times from day ``t``'s law; ``None`` draws once from
        every day's.
    n : int, default 1
        The number of draws when ``t`` is given.

    Returns
    -------
    torch.Tensor
        ``(n, d)``, or ``(T, d)`` when ``t`` is ``None``.
    """
    rows = self._rows(t, n)
    m = len(rows)
    r = torch.rand(m, generator=generator, dtype=torch.float64).numpy()
    w = torch.rand((m, self.series.d), generator=generator, dtype=torch.float64)
    regime = (r >= self.regime_probs[rows, 0]).astype(np.int64)
    days = self.days[rows]
    v = _rvine.inverse_rosenblatt(
      self.series.structure,
      self.series._pairs,
      self.series._parameter_fn(days, regime),
      clip_open(w.numpy()),
    )
    eta = special.ndtri(clip_open(v))
    return torch.from_numpy(self.mean[rows] + self.sd[rows] * eta)


def draw_series_dgp(
  d: int,
  *,
  seed: int,
  name: str = "S3",
  level_amplitude: tuple[float, float] = (1.0, 3.0),
  scale_amplitude: tuple[float, float] = (0.1, 0.5),
  ar: tuple[float, float] = (0.4, 0.8),
  forecast_share: float = 0.5,
  families: tuple[str, ...] = SERIES_FAMILIES,
  tau_lo: float = 0.2,
  tau_hi: float = 0.7,
  tree_decay: float = 0.7,
  strengths: tuple[float, float] = (0.6, 1.0),
  stay: tuple[float, float] = (0.97, 0.93),
) -> SeasonalRegimeSeries:
  """Draw one S3 truth.

  The draws, from ``numpy.random.default_rng(seed)`` in this order:
  ``beta_j``, ``phi_j``, ``g_j``, ``psi_j``, ``r_j`` (``d`` each), ``rho``,
  then per tree the edges' family indices.

  Parameters
  ----------
  d : int
      The number of variables, at least 2.
  seed : int
      The truth's seed.
  name : str, default "S3"
      The truth's label.
  level_amplitude, scale_amplitude, ar : tuple of float
      The ranges ``beta_j``, ``g_j`` and ``r_j`` are drawn from.
  forecast_share : float, default 0.5
      ``q``.
  families : tuple of str, default SERIES_FAMILIES
      The pair families drawn from.
  tau_lo, tau_hi : float, default 0.2 and 0.7
      The seasonal tau's range in the strong regime.
  tree_decay : float, default 0.7
      The tau factor per tree.
  strengths : tuple of float, default (0.6, 1.0)
      ``kappa`` of the calm and the strong regime.
  stay : tuple of float, default (0.97, 0.93)
      The regimes' staying probabilities.

  Returns
  -------
  SeasonalRegimeSeries
      The truth.
  """
  if d < 2:
    raise ValueError(f"draw_series_dgp: d must be >= 2; got {d}")
  rng = np.random.default_rng(seed)

  def draws(bounds: tuple[float, float]) -> tuple[float, ...]:
    return tuple(float(v) for v in rng.uniform(*bounds, size=d))

  beta, phi = draws(level_amplitude), draws((0.0, 1.0))
  gam, psi = draws(scale_amplitude), draws((0.0, 1.0))
  r = draws(ar)
  rho = float(rng.uniform())
  fams = tuple(
    tuple(families[int(i)] for i in rng.integers(len(families), size=d - t - 1))
    for t in range(d - 1)
  )
  return SeasonalRegimeSeries(
    level_amplitude=beta,
    level_phase=phi,
    scale_amplitude=gam,
    scale_phase=psi,
    ar=r,
    forecast_share=forecast_share,
    families=fams,
    tau_lo=tau_lo,
    tau_hi=tau_hi,
    tau_phase=rho,
    tree_decay=tree_decay,
    strengths=strengths,
    stay=stay,
    name=name,
  )
