"""The mixture truth: a Gaussian and a reflected Clayton copula, weighted by x.

``c(u | x) = w(x) c_G(u; rho(x)) + (1 - w(x)) c_C(u^S; theta(x))``:

* ``c_G`` is the Gaussian copula with equicorrelation ``rho = sin(pi tau_G /
  2)``;
* ``c_C`` is the exchangeable ``d``-variate Clayton copula with
  ``theta = 2 tau_C / (1 - tau_C)``, so ``tau_C`` is its pairwise Kendall's
  tau, evaluated at ``u^S``: ``u_j`` reflected to ``1 - u_j`` for ``j`` in a
  set ``S`` of ``floor(d / 2)`` coordinates drawn once per truth. Pairs
  across ``S`` and its complement depend negatively, pairs within either
  positively;
* ``w = 0.2 + 0.6 r_w(s_x)``, ``tau_G = 0.05 + 0.65 r_G(s_x)`` and
  ``tau_C = 0.05 + 0.65 r_C(s_x)``, each with its own shape drawn from
  :data:`~.shapes.SHAPES`, at the covariates' index ``s_x = (x2 + x3) / 2``.

The density is the weighted sum of the two closed forms,

* ``log c_G(u) = -((d - 1) log(1 - rho) + log(1 + (d - 1) rho)) / 2 -
  (z'R^{-1}z - z'z) / 2``, ``z = Phi^{-1}(u)``, with
  ``z'R^{-1}z = (z'z - rho (sum z)^2 / (1 + (d - 1) rho)) / (1 - rho)``;
* ``log c_C(v) = sum_{k<d} log(1 + k theta) - (1 + theta) sum log v_j -
  (d + 1/theta) log(sum v_j^{-theta} - d + 1)``.

**Sampling** maps ``d + 1`` uniforms: the last picks the Gaussian when it is
below ``w(x)``, and the first ``d`` go through that component's inverse
Rosenblatt transform. For the Gaussian, ``Z_k | Z_{<k}`` is normal with mean
``rho sum_{j<k} Z_j / (1 + (k - 2) rho)`` and variance
``1 - (k - 1) rho^2 / (1 + (k - 2) rho)``. For the Clayton,
``V_k | V_{<k}`` has the distribution function
``(1 + (V_k^{-theta} - 1) / A_k)^{-(1/theta + k - 1)}`` with
``A_k = 1 + sum_{j<k} (V_j^{-theta} - 1)``, inverted in closed form.
"""

from __future__ import annotations

import numpy as np
from scipy import special

from npcc.experiments.dgps.base import N_COVARIATES, CopulaDGP
from npcc.experiments.dgps.margins import (
  NOISES,
  LocationScaleMargins,
  draw_margins,
)
from npcc.experiments.dgps.shapes import (
  SHAPES,
  TAU_MAX,
  TAU_MIN,
  covariate_index,
  in_range,
)

#: The range of the Gaussian component's weight ``w(x)``.
WEIGHT_RANGE: tuple[float, float] = (0.2, 0.8)


def gaussian_equicorrelation_logpdf(
  u: np.ndarray, rho: np.ndarray
) -> np.ndarray:
  """Log density of the equicorrelation Gaussian copula, per row.

  Parameters
  ----------
  u : numpy.ndarray
      Copula-scale points, ``(n, d)``.
  rho : numpy.ndarray
      Each row's correlation, ``(n,)``, in ``(-1/(d-1), 1)``.

  Returns
  -------
  numpy.ndarray
      ``(n,)``.
  """
  d = u.shape[1]
  z = special.ndtri(u)
  zz = (z * z).sum(axis=1)
  sz = z.sum(axis=1)
  big = 1.0 + (d - 1) * rho
  quad = (zz - rho * sz * sz / big) / (1.0 - rho)
  logdet = (d - 1) * np.log1p(-rho) + np.log(big)
  return -0.5 * logdet - 0.5 * (quad - zz)


def gaussian_equicorrelation_inverse_rosenblatt(
  w: np.ndarray, rho: np.ndarray
) -> np.ndarray:
  """Inverse Rosenblatt transform of the equicorrelation Gaussian copula.

  Parameters
  ----------
  w : numpy.ndarray
      Independent uniforms, ``(n, d)``.
  rho : numpy.ndarray
      Each row's correlation, ``(n,)``.

  Returns
  -------
  numpy.ndarray
      ``(n, d)``.
  """
  e = special.ndtri(w)
  z = np.empty_like(e)
  total = np.zeros(e.shape[0])
  for k in range(e.shape[1]):
    # k earlier coordinates condition this one.
    denom = 1.0 + (k - 1) * rho
    mean = rho * total / denom if k else np.zeros_like(total)
    var = 1.0 - k * rho * rho / denom if k else np.ones_like(total)
    z[:, k] = mean + np.sqrt(var) * e[:, k]
    total = total + z[:, k]
  return special.ndtr(z)


def clayton_logpdf(v: np.ndarray, theta: np.ndarray) -> np.ndarray:
  """Log density of the exchangeable ``d``-variate Clayton copula, per row.

  Parameters
  ----------
  v : numpy.ndarray
      Copula-scale points, ``(n, d)``.
  theta : numpy.ndarray
      Each row's parameter, ``(n,)``, positive.

  Returns
  -------
  numpy.ndarray
      ``(n,)``.
  """
  d = v.shape[1]
  t = theta[:, None]
  logv = np.log(v)
  # log(sum v_j^-theta - d + 1) = log(1 + sum expm1(-theta log v_j)), with
  # every expm1 term non-negative, so the sum never cancels.
  a = -t * logv
  m = a.max(axis=1, keepdims=True)
  inner = np.exp(-m[:, 0]) + (np.exp(a - m) - np.exp(-m)).sum(axis=1)
  log_s = m[:, 0] + np.log(inner)
  k = np.arange(d)
  norm = np.log1p(k[None, :] * t).sum(axis=1)
  return norm - (1.0 + theta) * logv.sum(axis=1) - (d + 1.0 / theta) * log_s


def clayton_inverse_rosenblatt(w: np.ndarray, theta: np.ndarray) -> np.ndarray:
  """Inverse Rosenblatt transform of the exchangeable Clayton copula.

  Parameters
  ----------
  w : numpy.ndarray
      Independent uniforms, ``(n, d)``.
  theta : numpy.ndarray
      Each row's parameter, ``(n,)``, positive.

  Returns
  -------
  numpy.ndarray
      ``(n, d)``.
  """
  v = np.empty_like(w)
  acc = np.ones(w.shape[0])
  for k in range(w.shape[1]):
    alpha = 1.0 / theta + k
    # V_k^-theta - 1 = A_k (w^(-1/alpha) - 1).
    excess = acc * np.expm1(-np.log(w[:, k]) / alpha)
    v[:, k] = np.exp(-np.log1p(excess) / theta)
    acc = acc + excess
  return v


class MixtureDGP(CopulaDGP):
  """Gaussian and reflected Clayton copulas, mixed with weight ``w(x)``.

  Parameters
  ----------
  name : str
      The truth's label.
  margins : LocationScaleMargins
      The true margins.
  reflected : tuple of int
      ``S``, the zero-based coordinates the Clayton reflects.
  weight_shape, gaussian_shape, clayton_shape : str
      The shapes of ``w``, ``tau_G`` and ``tau_C``.
  weight_range : tuple of float, default WEIGHT_RANGE
      ``w``'s range.
  p : int, default N_COVARIATES
      The covariate dimension.
  """

  def __init__(
    self,
    name: str,
    margins: LocationScaleMargins,
    reflected: tuple[int, ...],
    weight_shape: str,
    gaussian_shape: str,
    clayton_shape: str,
    weight_range: tuple[float, float] = WEIGHT_RANGE,
    p: int = N_COVARIATES,
  ) -> None:
    super().__init__(name, margins, p, extra_uniforms=1)
    for label, value in (
      ("weight_shape", weight_shape),
      ("gaussian_shape", gaussian_shape),
      ("clayton_shape", clayton_shape),
    ):
      if value not in SHAPES:
        raise ValueError(
          f"MixtureDGP: {label} must be one of {SHAPES}; got {value!r}"
        )
    if any(not 0 <= j < margins.d for j in reflected):
      raise ValueError(
        f"MixtureDGP: reflected must index the {margins.d} coordinates; got "
        f"{reflected}"
      )
    lo, hi = weight_range
    if not 0.0 < lo <= hi < 1.0:
      raise ValueError(
        f"MixtureDGP: weight_range must satisfy 0 < lo <= hi < 1; got "
        f"{weight_range}"
      )
    self.reflected = tuple(sorted(reflected))
    self.weight_shape = weight_shape
    self.gaussian_shape = gaussian_shape
    self.clayton_shape = clayton_shape
    self.weight_range = weight_range
    self._mask = np.zeros(margins.d, dtype=bool)
    self._mask[list(self.reflected)] = True

  def parameters(
    self, x: np.ndarray
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``w(x)``, ``rho(x)`` and ``theta(x)`` per row.

    Parameters
    ----------
    x : numpy.ndarray
        Covariates, ``(n, p)``.

    Returns
    -------
    tuple of numpy.ndarray
        The Gaussian's weight, its correlation and the Clayton's parameter,
        each ``(n,)``.
    """
    s = covariate_index(x)
    w = in_range(*self.weight_range, self.weight_shape, s)
    tau_g = in_range(TAU_MIN, TAU_MAX, self.gaussian_shape, s)
    tau_c = in_range(TAU_MIN, TAU_MAX, self.clayton_shape, s)
    return w, np.sin(0.5 * np.pi * tau_g), 2.0 * tau_c / (1.0 - tau_c)

  def _reflect(self, u: np.ndarray) -> np.ndarray:
    return np.where(self._mask, 1.0 - u, u)

  def component_logpdfs(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Log densities of the two components at ``u``.

    Parameters
    ----------
    u : numpy.ndarray
        Copula-scale points, ``(n, d)``.
    x : numpy.ndarray
        Covariates, ``(n, p)``.

    Returns
    -------
    numpy.ndarray
        ``(n, 2)``: the Gaussian, then the reflected Clayton.
    """
    _, rho, theta = self.parameters(x)
    return np.column_stack(
      [
        gaussian_equicorrelation_logpdf(u, rho),
        clayton_logpdf(self._reflect(u), theta),
      ]
    )

  def _copula_logpdf(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
    w, _, _ = self.parameters(x)
    logw = np.column_stack([np.log(w), np.log1p(-w)])
    return special.logsumexp(logw + self.component_logpdfs(u, x), axis=1)

  def _copula_from_uniforms(self, w: np.ndarray, x: np.ndarray) -> np.ndarray:
    weight, rho, theta = self.parameters(x)
    d = self.d
    gauss = gaussian_equicorrelation_inverse_rosenblatt(w[:, :d], rho)
    clay = self._reflect(clayton_inverse_rosenblatt(w[:, :d], theta))
    return np.where((w[:, d] < weight)[:, None], gauss, clay)

  def to_dict(self) -> dict[str, object]:
    """A JSON-serializable record of the truth.

    Returns
    -------
    dict
        The shapes, the reflected set, the margins and the label.
    """
    return {
      "name": self.name,
      "d": self.d,
      "reflected": list(self.reflected),
      "weight_shape": self.weight_shape,
      "gaussian_shape": self.gaussian_shape,
      "clayton_shape": self.clayton_shape,
      "weight_range": list(self.weight_range),
      "location_slopes": list(self.margins.location_slopes),
      "log_scale_slopes": list(self.margins.log_scale_slopes),
      "noises": list(self.margins.noises),
    }


def draw_mixture_dgp(
  d: int,
  *,
  seed: int,
  name: str = "mixture",
  weight_range: tuple[float, float] = WEIGHT_RANGE,
  shapes: tuple[str, ...] = SHAPES,
  n_covariates: int = N_COVARIATES,
  location_slope_max: float = 2.0,
  log_scale_slope_max: float = 1.0,
  noises: tuple[str, ...] = NOISES,
) -> MixtureDGP:
  """Draw one mixture truth.

  The draws, from ``numpy.random.default_rng(seed)`` in this order: the
  margins, the shapes of ``w``, ``tau_G`` and ``tau_C``, and a permutation
  whose first ``floor(d / 2)`` entries are ``S``.

  Parameters
  ----------
  d : int
      The number of variables, at least 2.
  seed : int
      The truth's seed.
  name : str, default "mixture"
      The truth's label.
  weight_range : tuple of float, default WEIGHT_RANGE
      The range of the Gaussian's weight.
  shapes : tuple of str, default SHAPES
      The shapes drawn from.
  n_covariates : int, default N_COVARIATES
      The covariate dimension.
  location_slope_max, log_scale_slope_max : float
      The margins' slope bounds.
  noises : tuple of str, default NOISES
      The margins' error laws, cycled.

  Returns
  -------
  MixtureDGP
      The truth.
  """
  if d < 2:
    raise ValueError(f"draw_mixture_dgp: d must be >= 2; got {d}")
  bad = [v for v in shapes if v not in SHAPES]
  if bad or not shapes:
    raise ValueError(
      f"draw_mixture_dgp: shapes must be a non-empty subset of {SHAPES}; got "
      f"{shapes}"
    )
  rng = np.random.default_rng(seed)
  margins = draw_margins(
    d,
    rng,
    location_slope_max=location_slope_max,
    log_scale_slope_max=log_scale_slope_max,
    noises=noises,
  )
  pick = rng.integers(len(shapes), size=3)
  reflected = tuple(int(j) for j in rng.permutation(d)[: d // 2])
  return MixtureDGP(
    name,
    margins,
    reflected,
    shapes[int(pick[0])],
    shapes[int(pick[1])],
    shapes[int(pick[2])],
    weight_range=weight_range,
    p=n_covariates,
  )
