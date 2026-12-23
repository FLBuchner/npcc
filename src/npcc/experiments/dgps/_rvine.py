"""Exact density and (inverse) Rosenblatt transform of a non-simplified R-vine.

pyvinecopulib's ``Vinecop`` evaluates a simplified vine: one parameter per
pair copula, or one per row through its per-observation ``pdf``, but never a
parameter that depends on the values of the pair's conditioning variables,
and it has no per-row inverse Rosenblatt transform. These functions follow
vinecopulib's own recursions over the R-vine matrix (``Vinecop::pdf`` and
``Vinecop::inverse_rosenblatt``) and ask a callback for each pair's per-row
parameters, given the original-scale values ``u_{D_e}`` of its conditioning
set. The bivariate building blocks stay pyvinecopulib's, through the per-row
``parameters`` argument of ``Bicop.pdf``, ``hfunc1/2`` and ``hinv2``.

**Indexing.** Pairs are laid out ``[tree][edge]`` as in
``Vinecop.from_structure``: edge ``e`` of tree ``t`` joins the variable on
the diagonal of column ``e`` (natural order) with ``struct_array(t, e)``,
given ``struct_array(0..t-1, e)``. The conditioning set of every pair in
column ``e`` holds only variables of columns to its right, which is what
lets the inverse transform, walking the columns from the right, know
``u_{D_e}`` before it needs the pair.

**Density.** With ``u_{j|D}`` the conditional distribution functions the
recursion builds from the h-functions of the earlier trees, evaluated at
their own conditioning values, the density of a non-simplified vine is
``prod_e c_e(u_{a_e|D_e}, u_{b_e|D_e}; u_{D_e})``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pyvinecopulib as pv

#: ``(tree, edge, u_D) -> parameters``: ``u_D`` is ``(n, t)``, the original
#: scale values of the pair's conditioning variables in the order of the
#: R-vine matrix (empty in tree 0); the result is ``(n, 1)``.
ParameterFn = Callable[[int, int, np.ndarray], np.ndarray]


def conditioning_indices(
  structure: pv.RVineStructure, tree: int, edge: int
) -> list[int]:
  """Zero-based original variable indices of a pair's conditioning set.

  Parameters
  ----------
  structure : pyvinecopulib.RVineStructure
      The vine's structure.
  tree, edge : int
      The pair's zero-based tree and edge.

  Returns
  -------
  list of int
      The indices, in the order of the R-vine matrix's column.
  """
  order = structure.order
  return [
    int(order[structure.struct_array(s, edge, True) - 1]) - 1
    for s in range(tree)
  ]


def _pair_arguments(
  structure: pv.RVineStructure,
  tree: int,
  edge: int,
  first: list[np.ndarray],
  hfunc1: list[np.ndarray],
  hfunc2: list[np.ndarray],
) -> np.ndarray:
  m = structure.min_array(tree, edge)
  if m == structure.struct_array(tree, edge, True):
    second = hfunc2[m - 1]
  else:
    second = hfunc1[m - 1]
  return np.column_stack([first[edge], second])


def logpdf(
  structure: pv.RVineStructure,
  pairs: Sequence[Sequence[pv.Bicop]],
  parameters: ParameterFn,
  u: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  """Log density and Rosenblatt transform of the vine at ``u``.

  Parameters
  ----------
  structure : pyvinecopulib.RVineStructure
      The vine's structure, untruncated.
  pairs : sequence of sequence of pyvinecopulib.Bicop
      One carrier per pair, ``[tree][edge]``, evaluated at the per-row
      parameters ``parameters`` returns.
  parameters : ParameterFn
      The per-row parameters of each pair.
  u : numpy.ndarray
      Copula-scale observations, ``(n, d)``, in the open unit cube.

  Returns
  -------
  tuple of numpy.ndarray
      The log density, ``(n,)``, and the Rosenblatt transform, ``(n, d)``:
      column ``order[j] - 1`` holds the conditional distribution function of
      column ``j``'s diagonal variable given every variable to its right.
  """
  d = int(structure.dim)
  n = u.shape[0]
  order = structure.order
  hfunc2 = [u[:, order[j] - 1] for j in range(d)]
  hfunc1 = list(hfunc2)
  out = np.zeros(n)
  ros = np.empty_like(u)
  ros[:, order[d - 1] - 1] = u[:, order[d - 1] - 1]
  for tree in range(d - 1):
    next1, next2 = list(hfunc1), list(hfunc2)
    for edge in range(d - tree - 1):
      args = _pair_arguments(structure, tree, edge, hfunc2, hfunc1, hfunc2)
      cond = u[:, conditioning_indices(structure, tree, edge)]
      par = parameters(tree, edge, cond)
      cop = pairs[tree][edge]
      out += np.log(cop.pdf(args, parameters=par))
      if structure.needed_hfunc1(tree, edge):
        next1[edge] = cop.hfunc1(args, parameters=par)
      last = edge == d - tree - 2
      if last or structure.needed_hfunc2(tree, edge):
        next2[edge] = cop.hfunc2(args, parameters=par)
      if last:
        ros[:, order[edge] - 1] = next2[edge]
    hfunc1, hfunc2 = next1, next2
  return out, ros


def inverse_rosenblatt(
  structure: pv.RVineStructure,
  pairs: Sequence[Sequence[pv.Bicop]],
  parameters: ParameterFn,
  w: np.ndarray,
) -> np.ndarray:
  """Inverse Rosenblatt transform of independent uniforms ``w``.

  Parameters
  ----------
  structure : pyvinecopulib.RVineStructure
      The vine's structure, untruncated.
  pairs : sequence of sequence of pyvinecopulib.Bicop
      One carrier per pair, ``[tree][edge]``.
  parameters : ParameterFn
      The per-row parameters of each pair.
  w : numpy.ndarray
      Independent uniforms, ``(n, d)``, in the open unit cube, laid out as
      the Rosenblatt transform :func:`logpdf` returns.

  Returns
  -------
  numpy.ndarray
      The copula-scale draws, ``(n, d)``.
  """
  d = int(structure.dim)
  order = structure.order
  # hinv2[t][j]: column j's diagonal variable given its first t partners;
  # hinv2[0][j] is the variable itself.
  hinv2: list[list[np.ndarray | None]] = [[None] * d for _ in range(d)]
  hfunc1: list[list[np.ndarray | None]] = [[None] * d for _ in range(d)]
  for j in range(d):
    hinv2[d - j - 1][j] = w[:, order[j] - 1]
  hfunc1[0][d - 1] = hinv2[0][d - 1]
  u = np.empty_like(w)
  u[:, order[d - 1] - 1] = w[:, order[d - 1] - 1]
  for var in range(d - 2, -1, -1):
    for tree in range(d - var - 2, -1, -1):
      m = structure.min_array(tree, var)
      if m == structure.struct_array(tree, var, True):
        second = hinv2[tree][m - 1]
      else:
        second = hfunc1[tree][m - 1]
      first = hinv2[tree + 1][var]
      if first is None or second is None:
        raise RuntimeError(
          f"the R-vine recursion must have filled pair ({tree}, {var})'s "
          "arguments before it; the structure is not a valid R-vine"
        )
      cond = u[:, conditioning_indices(structure, tree, var)]
      par = parameters(tree, var, cond)
      cop = pairs[tree][var]
      args = np.column_stack([first, second])
      hinv2[tree][var] = cop.hinv2(args, parameters=par)
      if structure.needed_hfunc1(tree, var):
        args[:, 0] = hinv2[tree][var]
        hfunc1[tree + 1][var] = cop.hfunc1(args, parameters=par)
    top = hinv2[0][var]
    if top is None:
      raise RuntimeError(f"the R-vine recursion left column {var} empty")
    u[:, order[var] - 1] = top
  return u
