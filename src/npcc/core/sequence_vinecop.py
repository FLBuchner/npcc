"""Lead-wise vine forecasts using the continuous pyvinecopulib cascade."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Self

import torch
from pyvinecopulib import CVineStructure, RVineStructure
from pyvinecopulib.core import ControlsLike, NonSimplifiedContext, VinecopBase

from npcc.core._placement import TensorPlacement
from npcc.core.sequence import SequenceBackend
from npcc.core.sequence_bicop import (
  SequenceRosenblattBicop,
  _BlockModel,
  _BoundPair,
  _settings,
)

__all__ = ["SequenceRosenblattVinecop"]

_History = torch.Tensor | Mapping[tuple[int, int], torch.Tensor]


class _Cascade(TensorPlacement, VinecopBase[torch.Tensor]):
  """Bind the edge calls to the current complete forecast blocks."""

  supports_covariates = True
  supports_weights = False

  def __init__(
    self, vine: SequenceRosenblattVinecop, origins: torch.Tensor
  ) -> None:
    self._set_placement(vine._device)
    self._bind_vine(vine.structure, NonSimplifiedContext())
    self._pairs = {
      key: _BoundPair(pair, origins) for key, pair in vine._pairs.items()
    }

  def get_pair_copula(self, tree: int, edge: int) -> _BoundPair:
    """Return one pair with evaluation-local directional tables."""
    return self._pairs[tree, edge]


class SequenceRosenblattVinecop(_BlockModel):
  """A fixed non-simplified vine evaluated jointly across forecast leads.

  For B origins, S scenarios, H horizons and d variables the inputs and
  transform outputs have shape (B, S, H, d). Each lead has its own vine
  distribution. Draw indices carry no trajectory interpretation.
  """

  def fit(
    self,
    data: torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    backend: SequenceBackend,
    x: torch.Tensor | None = None,
    horizon: int | None = None,
    conditional_history: _History | None = None,
    structure: RVineStructure | None = None,
  ) -> Self:
    """Bind verified marginal and higher-tree PIT histories.

    Parameters
    ----------
    data : torch.Tensor
        Marginal PITs, shape (B, L, d). NaNs denote unavailable ranks.
    controls : ControlsLike, optional
        Numerical settings for every pair.
    backend : SequenceBackend
        Frozen forecaster shared by all pairs.
    x : torch.Tensor, optional
        External predictors known at issue time, shape (B, L+H, K).
    horizon : int, optional
        Number of future steps, inferred from x when present.
    conditional_history : torch.Tensor or mapping, optional
        For the default three-variable C-vine, the last two columns of the
        first-tree Rosenblatt transform, shape (B, L, 2). For any structure,
        supply a mapping from every higher-tree (tree, edge) zero-based key
        to its two historical conditional ranks in edge order. Each rank
        must come from the forecast available at its own historical origin.
    structure : RVineStructure, optional
        Defaults to a full C-vine with the first column as root.

    Returns
    -------
    SequenceRosenblattVinecop
        This vine.
    """
    settings = _settings(controls)
    self._set_placement(backend.device)
    hist = self._prep(data)
    if hist.ndim != 3 or hist.shape[-1] < 2:
      raise ValueError(
        f"data must have shape (B, L, d) for d >= 2; got {hist.shape}"
      )
    d = hist.shape[-1]
    default = CVineStructure(list(range(d, 0, -1)))
    s = default if structure is None else structure
    if s.dim != d or s.trunc_lvl < 1:
      raise ValueError(
        f"structure must have dimension {d} and at least one tree"
      )
    if isinstance(conditional_history, torch.Tensor):
      if d != 3 or list(s.order) != [3, 2, 1] or s.struct_array(0, 0) != 1:
        raise ValueError(
          "A tensor of conditional ranks requires the default 3D C-vine"
        )
      # Replay emits (second|first, third|first), while upstream traverses
      # the conditional edge in (third|first, second|first) order.
      ranks = {(1, 0): conditional_history.flip(-1)}
    else:
      ranks = {} if conditional_history is None else dict(conditional_history)
    keys = {(t, e) for t in range(1, s.trunc_lvl) for e in range(d - t - 1)}
    if set(ranks) != keys:
      raise ValueError(
        f"conditional_history must cover edges {sorted(keys)}; got {list(ranks)}"
      )
    pairs = {}
    for t in range(s.trunc_lvl):
      for e in range(d - t - 1):
        columns = [s.struct_array(j, e) - 1 for j in range(t)]
        scores = (
          ranks[t, e]
          if t
          else hist[:, :, [s.order[e] - 1, s.struct_array(t, e) - 1]]
        )
        pairs[t, e] = SequenceRosenblattBicop.from_data(
          scores,
          settings,
          backend=backend,
          x=x,
          horizon=horizon,
          conditioning_history=hist[:, :, columns] if t else None,
        )
    self._pairs = pairs
    self.structure = s
    self._backend, self._controls = backend, settings
    self._b, self._h, self._d = hist.shape[0], pairs[0, 0]._h, d
    return self

  @classmethod
  def from_data(
    cls,
    data: torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    backend: SequenceBackend,
    x: torch.Tensor | None = None,
    horizon: int | None = None,
    conditional_history: _History | None = None,
    structure: RVineStructure | None = None,
  ) -> Self:
    """Construct and bind a vine using the arguments of fit."""
    return cls().fit(
      data,
      controls,
      backend=backend,
      x=x,
      horizon=horizon,
      conditional_history=conditional_history,
      structure=structure,
    )

  @classmethod
  def first_tree(
    cls,
    data: torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    backend: SequenceBackend,
    x: torch.Tensor | None = None,
    horizon: int | None = None,
  ) -> Self:
    """Bind the first tree for chronological replay of conditional ranks.

    Parameters
    ----------
    data : torch.Tensor
        Historical marginal PITs of shape (B, L, d).
    controls : ControlsLike, optional
        Numerical settings for all pairs.
    backend : SequenceBackend
        Frozen forecaster for the historical issue.
    x : torch.Tensor, optional
        Known external predictors at the historical issue.
    horizon : int, optional
        Number of steps, inferred from x when present.

    Returns
    -------
    SequenceRosenblattVinecop
        The first tree of the default C-vine. Its Rosenblatt transform
        returns the root PIT and each other PIT conditional on the root.
    """
    if data.ndim != 3 or data.shape[-1] < 2:
      raise ValueError(
        f"data must have shape (B,L,d) for d >= 2; got {data.shape}"
      )
    tree = CVineStructure(list(range(data.shape[-1], 0, -1)), trunc_lvl=1)
    return cls.from_data(
      data, controls, backend=backend, x=x, horizon=horizon, structure=tree
    )

  def _eval(self, method: str, u: torch.Tensor) -> torch.Tensor:
    values = self._inputs(u)
    blocks = values.reshape(-1, self._h, self._d)
    results = []
    for sl, origins in self._chunks_for(self._b, values.shape[1]):
      cascade = _Cascade(self, origins)
      results.append(getattr(cascade, method)(blocks[sl].flatten(0, 1)))
    shape = values.shape[:-1] if method == "logpdf" else values.shape
    return torch.cat(results).reshape(shape)

  def logpdf(self, u: torch.Tensor) -> torch.Tensor:
    """Return one log density per origin, scenario and lead."""
    return self._eval("logpdf", u)

  def pdf(self, u: torch.Tensor) -> torch.Tensor:
    """Return one density per origin, scenario and lead."""
    return self.logpdf(u).exp()

  def rosenblatt(self, u: torch.Tensor) -> torch.Tensor:
    """Transform PIT vectors into conditional ranks in variable order."""
    return self._eval("rosenblatt", u)

  def inverse_rosenblatt(self, u: torch.Tensor) -> torch.Tensor:
    """Map independent uniforms to PIT vectors in variable order."""
    return self._eval("inverse_rosenblatt", u)

  def sample(self, n: int, *, seeds: Sequence[int] = ()) -> torch.Tensor:
    """Generate independent draws across leads.

    Parameters
    ----------
    n : int
        Number of draws per origin and lead.
    seeds : sequence of int, optional
        One seed for the entire block. For keyed streams, generate the
        uniforms externally and call inverse_rosenblatt.

    Returns
    -------
    torch.Tensor
        PIT draws of shape (B, n, H, d).
    """
    return self.inverse_rosenblatt(self._uniforms(n, seeds))
