"""Read finished cells from study output directories, without writing there.

A study's output directory holds one folder per cell under ``cells/``, its
row tables written first and a ``DONE`` marker last
(:func:`~npcc.experiments._study.sweep`). :func:`collect` reads the row
tables of every folder that has its marker, from any number of directories
-- the parts of one study run on different machines -- and stacks them.

**One copy of each cell.** A key is read once per part. A key found in two
directories of one part is read from neither unless the input says which
copy counts: a rerun of a cell under the same key replaces the copy it
supersedes only where ``supersede`` names the pair of directories, and the
superseded copies are listed. Two copies with no such declaration are
refused, never resolved by input order: one may be a copy of the other,
or a rerun under new code, and only the caller knows which.

Nothing is written under an input directory, so a directory a running job
is still filling can be read as it is: a cell without its marker is
skipped, and a later collection picks it up.

**Arms.** A cell's ``arms`` table says which arms it holds and which are
pending: skipped when it was computed, to be added later
(:func:`~npcc.experiments.study.runner.add_arms`). A pending arm has no
rows in the other tables, so it enters no paired difference, and
:func:`pending_arms` lists it. An arm fitted with another training than
the study's is labeled ``<decomposition>-<training>``, such as
``vine-ranks``; its rows are read only when asked for by that label, so
no table mixes two trainings of one arm unasked.

**Added arms.** A root that arms were added into
(:func:`~npcc.experiments.study.runner.add_arms` with ``into``) holds, per
cell, the added arms' rows alone. Given as ``added``, its rows are read
beside the cell chosen from the input directories, each in place of any
rows of the same label the cell holds, and :attr:`Collected.added` lists
every such copy.

**Failed rebuilds.** A vine rebuilt from its stored fit gives three arms,
its refit-averaged vine and its two densities (:data:`REBUILT_SUFFIXES`),
and the ``arms`` table records each one's rebuild check. Where any of them
failed it, the three are of a rebuild that does not reproduce the stored
fit: their rows leave every table but ``arms`` and the cell's pointwise
rows, and :attr:`Collected.dropped` lists each, unless the cell is
accepted by key. The chain, the stored vine, the references and the
constant copulas stay.

**Adopted trainings.** A study may adopt one training of a decomposition
(:data:`ADOPTABLE`) per ``d`` and per part, such as the vine on 10 folds
at ``d <= 10`` and on 20 at ``d = 20`` (:class:`Adopted`). Where one
applies, the adopted arm's rows read as the decomposition itself, its
other trainings and the study's own are left out (the TLL vine, no
training of the study's vine, is kept), and a cell that holds the
decomposition in any training, done or pending, but no score of the
adopted one is refused: left out of every table and listed, never read
with another training in its place.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from npcc.core import FitControlsRosenblattBicop
from npcc.experiments._study import read_table

__all__ = [
  "ADOPTABLE",
  "BASE_ARMS",
  "CLIP_EPS",
  "CONSTANT",
  "MIN_ESS_SHARE",
  "REBUILT_SUFFIXES",
  "SERIES_SE_LAG",
  "Adopted",
  "Collected",
  "cell_commits",
  "clipped_points",
  "collect",
  "first_member_ratios",
  "log_mean_exp",
  "newey_west_se",
  "pending_arms",
  "pointwise_masses",
  "pointwise_pairs",
  "series_errors",
  "unclipped_divergences",
]

logger = logging.getLogger(__name__)

#: The row tables a simulation study's cell holds
#: (:data:`~npcc.experiments.study.runner.TABLES`).
STUDY_TABLES: tuple[str, ...] = (
  "cells",
  "pits",
  "members",
  "scores",
  "timing",
  "arms",
)

#: The row tables :func:`collect` chooses a study's cells by: ``cells`` for
#: the replicates, ``scores`` and ``arms`` for an adopted training. The
#: others decide no cell's copy, so a caller that needs the choice alone
#: reads these, and keeps the cells the full tables give.
SELECTION_TABLES: tuple[str, ...] = ("cells", "scores", "arms")

#: The decomposition of every constant copula's rows
#: (:data:`~npcc.experiments.study.constant.DECOMPOSITION`): each is a
#: density, so no mass of one is estimated.
CONSTANT = "constant"

#: The suffixes of the arms one rebuild of a vine gives, such as
#: ``vine-folds10-refit``: its refit-averaged vine, its one-direction vine
#: and its order mixture.
REBUILT_SUFFIXES: tuple[str, ...] = ("-refit", "-onedir", "-orders")

#: The decompositions a study may adopt a training of.
ADOPTABLE: tuple[str, ...] = ("vine", "svine")

#: The copula backend of the TLL vine, which shares the ``vine`` label and
#: is no training of the study's vine.
_TLL = "tll"

#: The arm labels a study fits with its own settings; any other label in a
#: ``decomposition`` column is an arm added with another training.
BASE_ARMS: tuple[str, ...] = (
  "chain",
  "vine",
  "svine",
  "recal",
  "independence",
)


@dataclass(frozen=True)
class Adopted:
  """One adopted training: the arm ``label`` read as its decomposition.

  Attributes
  ----------
  label : str
      ``<decomposition>-<training>``, the decomposition in
      :data:`ADOPTABLE`, such as ``vine-folds10``.
  d : int or None, default=None
      The dimension it applies at; ``None`` for every ``d`` without an
      entry of its own.
  part : str or None, default=None
      The part it applies to; ``None`` for every part without an entry of
      its own.
  """

  label: str
  d: int | None = None
  part: str | None = None

  def __post_init__(self) -> None:
    """Refuse a label that names no adoptable decomposition's training."""
    decomposition, _, training = self.label.partition("-")
    if decomposition not in ADOPTABLE or not training:
      raise ValueError(
        "an adopted label must read <decomposition>-<training>, the "
        f"decomposition one of {list(ADOPTABLE)}, such as vine-folds10; "
        f"got {self.label!r}"
      )

  @property
  def decomposition(self) -> str:
    """The decomposition the label is read as."""
    return self.label.partition("-")[0]

  @property
  def training(self) -> str:
    """The training the label names."""
    return self.label.partition("-")[2]


@dataclass
class Collected:
  """The finished cells of one or more output directories.

  Attributes
  ----------
  tables : dict of str to pandas.DataFrame
      Each row table stacked over the cells, empty when no cell has it, with
      a ``part`` column naming the input it came from.
  sources : pandas.DataFrame
      One row per cell kept: ``cell``, its key, ``part``, the label of its
      input, and ``source``, the directory it was read from.
  superseded : pandas.DataFrame
      One row per copy left unread because a declared rerun replaces it:
      ``cell``, ``part``, ``old``, the directory left unread, and ``new``,
      the directory read.
  fmt : str
      The cells' table format.
  arms : tuple of str
      The arms of other trainings than the study's read, by label; every
      other such arm's rows are left out.
  adopt : tuple of Adopted
      The trainings read as their decompositions. Empty: the study's own.
  refused : pandas.DataFrame
      One row per finished cell and part left out because it holds no score
      of a label adopted there: ``cell``, ``part``, ``d``, ``expected``.
  overlays : pandas.DataFrame
      One row per cell whose constant copulas are read from a constant
      pass's copy beside the cell itself (:func:`collect`'s ``constant``):
      ``cell``, ``part``, ``source``, the pass's folder.
  hidden : pandas.DataFrame
      One row per arm a superseded copy holds and the copy read lacks:
      ``cell``, ``part``, ``old``, ``new``, ``arm`` (``decomposition``,
      a colon and the copula backend).
  dropped : pandas.DataFrame
      The arms left out of a failed rebuild (see the module's notes):
      ``part``, ``cell``, ``arm``, ``copula_backend``, ``reason``.
  added : pandas.DataFrame
      One row per cell of a root arms were added into (:func:`collect`'s
      ``added``): ``cell``, ``part``, ``source``, the root, ``status``
      (``read``, or ``unheld`` for a key no input holds), ``arms``, the
      labels it holds, and ``margins``, those its ``arms`` rows record
      (``stored`` or ``refit``).
  """

  tables: dict[str, pd.DataFrame]
  sources: pd.DataFrame
  superseded: pd.DataFrame = field(default_factory=pd.DataFrame)
  fmt: str = "parquet"
  arms: tuple[str, ...] = ()
  adopt: tuple[Adopted, ...] = ()
  refused: pd.DataFrame = field(default_factory=pd.DataFrame)
  overlays: pd.DataFrame = field(default_factory=pd.DataFrame)
  hidden: pd.DataFrame = field(default_factory=pd.DataFrame)
  added: pd.DataFrame = field(default_factory=pd.DataFrame)
  dropped: pd.DataFrame = field(default_factory=pd.DataFrame)

  def read_pointwise(self, key: str, part: str, source: Path) -> pd.DataFrame:
    """A cell's ``pointwise`` table, with its overlaid constant copulas.

    Parameters
    ----------
    key : str
        The cell's key.
    part : str
        Its part.
    source : pathlib.Path
        The folder it is read from.

    Returns
    -------
    pandas.DataFrame
        The table as stored, its constant rows replaced by those of the
        constant pass's copy where :attr:`overlays` names one, and with
        the rows of a root arms were added into where :attr:`added` names
        one, in place of the cell's rows of the same labels; without the
        rows of the arms :attr:`dropped` lists.
    """
    stored = read_table(source / "cells" / key / "pointwise", self.fmt)
    if not self.added.empty:
      stored = self._with_added(stored, key, part)
    if not self.dropped.empty:
      stored = _without_dropped(stored, self.dropped, key, part)
    if self.overlays.empty:
      return stored
    held = self.overlays[
      (self.overlays["cell"] == key)
      & (self.overlays["part"] == part)
      & (self.overlays["status"] == "read")
    ]
    if held.empty:
      return stored
    folder = Path(str(held["source"].iloc[0])) / "cells" / key
    extra = read_table(folder / "pointwise", self.fmt)
    if extra.empty or "decomposition" not in extra.columns:
      return stored
    extra = extra[extra["decomposition"].astype(str) == CONSTANT]
    if not stored.empty and "decomposition" in stored.columns:
      stored = stored[stored["decomposition"].astype(str) != CONSTANT]
    return cast("pd.DataFrame", pd.concat([stored, extra], ignore_index=True))

  def _with_added(
    self, stored: pd.DataFrame, key: str, part: str
  ) -> pd.DataFrame:
    """A cell's ``pointwise`` rows with those of its added copy, if read."""
    held = self.added[
      (self.added["cell"] == key)
      & (self.added["part"] == part)
      & (self.added["status"] == "read")
    ]
    if held.empty:
      return stored
    folder = Path(str(held["source"].iloc[0])) / "cells" / key
    extra = read_table(folder / "pointwise", self.fmt)
    if extra.empty or "decomposition" not in extra.columns:
      return stored
    if not stored.empty and "decomposition" in stored.columns:
      labels = set(extra["decomposition"].astype(str))
      stored = stored[~stored["decomposition"].astype(str).isin(labels)]
    return cast("pd.DataFrame", pd.concat([stored, extra], ignore_index=True))

  def adopted(
    self, decomposition: str, d: int, part: str | None = None
  ) -> str | None:
    """The label read as ``decomposition`` at ``d`` in ``part``.

    Parameters
    ----------
    decomposition : str
        The decomposition, such as ``vine``.
    d : int
        The dimension.
    part : str or None, default=None
        The part; ``None`` matches only entries for every part.

    Returns
    -------
    str or None
        The adopted label, the most specific entry first (part and ``d``,
        then part, then ``d``, then neither), or ``None`` where the study's
        own training is read.
    """
    return _adopted_label(self.adopt, decomposition, d, part)

  def training_at(self, d: int, decomposition: str = "vine") -> str:
    """The training of ``decomposition`` read at ``d``, if one for all parts.

    Parameters
    ----------
    d : int
        The dimension.
    decomposition : str, default="vine"
        The decomposition.

    Returns
    -------
    str
        The adopted training at ``d`` where every part that adopts one
        adopts the same, ``""`` otherwise.
    """
    parts = [None, *self.labels()] if not self.sources.empty else [None]
    labels = {
      label
      for part in parts
      if (label := self.adopted(decomposition, d, part)) is not None
    }
    if len(labels) != 1:
      return ""
    return next(iter(labels)).partition("-")[2]

  def expected_labels(self) -> dict[tuple[str, str], dict[str, str]]:
    """Each cell's adopted labels, by part and cell, then by decomposition.

    Returns
    -------
    dict
        ``(part, cell)`` to a decomposition's adopted label, for the cells
        at a ``d`` and part that adopt one.
    """
    cells = self.tables.get("cells", pd.DataFrame())
    if not self.adopt or cells.empty:
      return {}
    parts = cells["part"] if "part" in cells.columns else [""] * len(cells)
    out: dict[tuple[str, str], dict[str, str]] = {}
    for part, cell, d in zip(parts, cells["cell"], cells["d"], strict=True):
      found = {
        name: label
        for name in ADOPTABLE
        if (label := self.adopted(name, int(d), str(part))) is not None
      }
      if found:
        out[(str(part), str(cell))] = found
    return out

  def select(
    self, frame: pd.DataFrame, part: str | None = None
  ) -> pd.DataFrame:
    """The rows of a cell table that belong to the arms read.

    Parameters
    ----------
    frame : pandas.DataFrame
        A table with a ``decomposition`` column, or any other, which is
        returned as it is.
    part : str or None, default=None
        The part a table without a ``part`` column was read from, such as
        one cell's ``pointwise``; ``None`` reads it as ``""``.

    Returns
    -------
    pandas.DataFrame
        Without the rows of an arm of another training not in :attr:`arms`;
        a row of no arm, such as a margin's timing, is kept. Where a cell's
        part and ``d`` adopt a training (:attr:`adopt`), that label's rows
        read as its decomposition, and the decomposition's other trainings
        and the study's own are left out but the TLL vine's.
    """
    if frame.empty or "decomposition" not in frame.columns:
      return frame
    label = frame["decomposition"]
    adopted = {entry.label for entry in self.adopt}
    asked = label.isna() | label.isin([*BASE_ARMS, *self.arms, *adopted])
    expected = self.expected_labels()
    if expected and "cell" in frame.columns:
      parts = (
        frame["part"].astype(str)
        if "part" in frame.columns
        else pd.Series(part or "", index=frame.index)
      )
      where = parts + "/" + frame["cell"].astype(str)
      base = label.astype(str).str.partition("-")[0]
      tll = (
        frame["copula_backend"] == _TLL
        if "copula_backend" in frame.columns
        else pd.Series(False, index=frame.index)
      )
      target = pd.Series(False, index=frame.index)
      for name in ADOPTABLE:
        wanted = where.map(
          {f"{p}/{c}": d[name] for (p, c), d in expected.items() if name in d}
        )
        here = (base == name) & wanted.notna()
        is_target = here & (label == wanted)
        other = here & ~is_target & ~tll & ~label.isin(self.arms)
        asked &= ~other
        target |= is_target
      stray = label.isin(adopted - set(self.arms)) & ~target
      asked &= ~stray
      frame = frame.assign(decomposition=label.where(~target, base))
    if asked.all():
      return frame
    return cast("pd.DataFrame", frame[asked].reset_index(drop=True))

  def cell_dir(self, key: str) -> Path:
    """The folder a kept cell was read from.

    Parameters
    ----------
    key : str
        The cell's key; within one part, every key is read once.

    Returns
    -------
    pathlib.Path
        ``<source>/cells/<key>``.
    """
    row = self.sources.loc[self.sources["cell"] == key, "source"]
    return Path(str(row.iloc[0])) / "cells" / key

  def part(self, label: str) -> Collected:
    """The cells of one part alone.

    Parameters
    ----------
    label : str
        The part's label.

    Returns
    -------
    Collected
        Its tables and sources, which hold every key once.
    """
    tables = {
      name: frame[frame["part"] == label].reset_index(drop=True)
      if "part" in frame.columns
      else frame
      for name, frame in self.tables.items()
    }
    sources = self.sources[self.sources["part"] == label]
    superseded = (
      self.superseded[self.superseded["part"] == label].reset_index(drop=True)
      if not self.superseded.empty
      else self.superseded
    )
    return replace(
      self,
      tables=tables,
      sources=sources.reset_index(drop=True),
      superseded=superseded,
    )

  def restrict(self, reps: Collection[int], d: int | None = None) -> Collected:
    """The cells of some replicates alone, at one ``d`` or at every one.

    Parameters
    ----------
    reps : collection of int
        The replicates to keep, read off each cell's ``cells`` row.
    d : int or None, default=None
        The dimension restricted; the cells of every other ``d`` are all
        kept. ``None`` restricts every ``d``.

    Returns
    -------
    Collected
        Their tables and sources; every other cell is dropped from both, so
        nothing read later through :meth:`cell_dir` reaches it either. A
        cell is dropped whole, every arm's rows with it, so each row left
        reads the same replicates.
    """
    cells = self.tables.get("cells", pd.DataFrame())
    if cells.empty:
      keep: set[object] = set()
    else:
      held = cells["rep"].isin(list(reps))
      if d is not None:
        held |= cells["d"] != d
      keep = set(cells.loc[held, "cell"])
    tables = {
      name: frame[frame["cell"].isin(keep)].reset_index(drop=True)
      if "cell" in frame.columns
      else frame
      for name, frame in self.tables.items()
    }
    sources = self.sources[self.sources["cell"].isin(keep)]
    superseded = (
      self.superseded[self.superseded["cell"].isin(keep)].reset_index(drop=True)
      if not self.superseded.empty
      else self.superseded
    )
    return replace(
      self,
      tables=tables,
      sources=sources.reset_index(drop=True),
      superseded=superseded,
    )

  def labels(self) -> list[str]:
    """The parts' labels, in input order.

    Returns
    -------
    list of str
        Each label once.
    """
    return list(dict.fromkeys(self.sources["part"]))


def collect(
  dirs: Sequence[Path],
  tables: Sequence[str] = STUDY_TABLES,
  fmt: str = "parquet",
  labels: Sequence[str] | None = None,
  arms: Sequence[str] = (),
  supersede: Sequence[tuple[Path, Path]] = (),
  adopt: Sequence[Adopted] = (),
  constant: Sequence[Path] = (),
  constant_labels: Sequence[str] | None = None,
  added: Sequence[Path] = (),
  added_labels: Sequence[str] | None = None,
  accept_rebuilds: Collection[str] = (),
) -> Collected:
  """Stack the row tables of every finished cell under ``dirs``.

  Parameters
  ----------
  dirs : sequence of pathlib.Path
      Output directories, each with a ``cells`` folder.
  tables : sequence of str, optional
      The row tables to read from each cell.
  fmt : str, default="parquet"
      The cells' table format.
  labels : sequence of str, or None, default=None
      A part's label per directory; ``None`` puts every directory in one
      part, ``""``. A key is read once per part, so the parts of one run
      split between machines share a label, and runs that reuse another's
      cell keys under other settings -- S4's reruns of S1's cells -- each
      take their own.
  arms : sequence of str, default=()
      Arms of other trainings than the study's to read, by label, such as
      ``vine-ranks``; the rows of every other such arm are left out.
  supersede : sequence of (pathlib.Path, pathlib.Path), default=()
      Pairs ``(old, new)`` of input directories of one part: a key finished
      in both is read from ``new`` alone. Every other key of ``old`` is
      still read.
  adopt : sequence of Adopted, default=()
      The trainings read as their decompositions, by ``d`` and part, such
      as ``[Adopted("vine-folds10"), Adopted("vine-folds20", d=20)]``. A
      cell that holds an adopted decomposition but no score of its adopted
      label is refused, and listed in :attr:`Collected.refused`.
  constant : sequence of pathlib.Path, default=()
      Folders written by the constant copulas' pass, each a copy of the
      cells it covers with their constant rows merged in. Only those rows
      are read, beside the cell chosen from ``dirs``, so that an arm added
      to the cell after the copy was made is still read. A copy whose
      chain or independence scores differ from the cell's was made from
      other margins and is not read, with a warning; a copy of a cell no
      input holds is not read either. :attr:`Collected.overlays` lists
      each copy with its ``status`` (``read``, ``stale``, ``unheld``). A
      ``supersede`` pair may name two of these folders, for a key both
      hold.
  constant_labels : sequence of str, or None, default=None
      A part's label per ``constant`` folder; ``None`` puts each in the
      part ``""``.
  added : sequence of pathlib.Path, default=()
      Roots that arms were added into
      (:func:`~npcc.experiments.study.runner.add_arms` with ``into``),
      each holding, per finished cell, the added arms' rows alone, such as
      a vine's ``-refit``, ``-onedir`` and ``-orders`` outputs. Every
      table's rows of those arms, in such a cell, are read beside the
      cell chosen from ``dirs``, in place of the cell's rows of the same
      labels; a cell no input holds is not read. :attr:`Collected.added` lists each.
  added_labels : sequence of str, or None, default=None
      A part's label per ``added`` root; ``None`` puts each in the part
      ``""``.
  accept_rebuilds : collection of str, default=()
      Keys of cells whose failed rebuild is read all the same (see the
      module's notes). Never a default: a cell is accepted by name, and a
      key that names no failed rebuild is warned about.

  Returns
  -------
  Collected
      The stacked tables and where each cell came from.

  Raises
  ------
  FileNotFoundError
      If a directory has no ``cells`` folder.
  ValueError
      If ``labels`` does not give one label per directory; if a ``supersede``
      pair names a directory not among ``dirs``, or two of different parts;
      or if a key is finished in two directories of one part and no
      ``supersede`` pair says which copy is read; or if two adopted labels
      cover one decomposition, ``d`` and part; or if two ``constant``
      folders of one part hold a key and no pair says which is read; or if
      two ``added`` roots of one part hold a key.
  """
  adopt = tuple(dict.fromkeys(adopt))
  scopes: dict[tuple[str, int | None, str | None], str] = {}
  for entry in adopt:
    scope = (entry.decomposition, entry.d, entry.part)
    if scopes.setdefault(scope, entry.label) != entry.label:
      raise ValueError(
        "adopt must name one label per decomposition, d and part; got "
        f"{scopes[scope]} and {entry.label} for {scope}"
      )
  names = [""] * len(dirs) if labels is None else list(labels)
  if len(names) != len(dirs):
    raise ValueError(
      f"labels must give one label per directory; got {len(names)} for "
      f"{len(dirs)}"
    )
  roots = [Path(root) for root in dirs]
  layers = [Path(root) for root in constant]
  layer_names = (
    [""] * len(layers) if constant_labels is None else list(constant_labels)
  )
  if len(layer_names) != len(layers):
    raise ValueError(
      "constant_labels must give one label per constant folder; got "
      f"{len(layer_names)} for {len(layers)}"
    )
  given = {root.resolve(): root for root in (*roots, *layers)}
  part_of = dict(zip(roots, names, strict=True))
  part_of.update(zip(layers, layer_names, strict=True))
  replaced: set[tuple[Path, Path]] = set()
  for old, new in supersede:
    found_old = given.get(Path(old).resolve())
    found_new = given.get(Path(new).resolve())
    if found_old is None or found_new is None:
      raise ValueError(
        "supersede must name two input directories; got "
        f"{old} -> {new}, inputs {[str(r) for r in (*roots, *layers)]}"
      )
    if part_of[found_old] != part_of[found_new]:
      raise ValueError(
        "supersede must name two directories of one part; got "
        f"{old} ({part_of[found_old]!r}) -> {new} ({part_of[found_new]!r})"
      )
    replaced.add((found_old, found_new))

  found: dict[tuple[str, str], list[Path]] = {}
  for label, root in zip(names, roots, strict=True):
    cells = root / "cells"
    if not cells.is_dir():
      raise FileNotFoundError(
        f"an output directory must hold a cells folder; got {root}"
      )
    for cell_dir in sorted(cells.iterdir()):
      if (cell_dir / "DONE").exists():
        found.setdefault((label, cell_dir.name), []).append(root)

  chosen: dict[tuple[str, str], Path] = {}
  left: list[dict[str, str]] = []
  for (label, key), held in found.items():
    kept = [
      root
      for root in held
      if not any((root, other) in replaced for other in held)
    ]
    if len(kept) != 1:
      raise ValueError(
        f"collect must read cell {key} once in part {label!r}; got it "
        f"finished in {[str(r) for r in held]}, with no supersede pair "
        "saying which copy is read. Declare the rerun's directory as "
        "superseding the other (--supersede OLD=NEW), or leave one out."
      )
    chosen[(label, key)] = kept[0]
    left.extend(
      {"cell": key, "part": label, "old": str(root), "new": str(kept[0])}
      for root in held
      if root != kept[0]
    )

  parts: dict[str, list[pd.DataFrame]] = {name: [] for name in tables}
  read: list[tuple[str, str, Path]] = []
  for label, root in zip(names, roots, strict=True):
    for cell_dir in sorted((root / "cells").iterdir()):
      key = cell_dir.name
      if chosen.get((label, key)) != root:
        continue
      read.append((label, key, root))
      for name in tables:
        frame = read_table(cell_dir / name, fmt)
        if not frame.empty:
          parts[name].append(frame.assign(part=label))
  overlays = _overlays(chosen, layers, layer_names, replaced, fmt)
  overlaid = {
    (str(r.part), str(r.cell)): Path(str(r.source))
    for r in overlays[overlays["status"] == "read"].itertuples(index=False)
  }
  for (label, key), folder in overlaid.items():
    for name in tables:
      frame = read_table(folder / "cells" / key / name, fmt)
      if frame.empty or "decomposition" not in frame.columns:
        continue
      mine = frame[frame["decomposition"].astype(str) == CONSTANT]
      parts[name].append(mine.assign(part=label, _overlay=True))
  for name, frames in parts.items():
    parts[name] = [_without_shadowed(f, overlaid) for f in frames]
  extra = _added_cells(chosen, added, added_labels, fmt)
  if not extra.empty:
    shadowed: dict[tuple[str, str], set[str]] = {}
    for row in extra[extra["status"] == "read"].itertuples(index=False):
      where = (str(row.part), str(row.cell))
      folder = Path(str(row.source)) / "cells" / str(row.cell)
      shadowed[where] = set(str(row.arms).split(",")) - {""}
      for name in tables:
        # Only the added arms' rows: a refit's margin rows are the pass's.
        frame = read_table(folder / name, fmt)
        if frame.empty or "decomposition" not in frame.columns:
          continue
        mine = frame[frame["decomposition"].astype(str).isin(shadowed[where])]
        parts[name].append(mine.assign(part=where[0], _added=True))
    for name, frames in parts.items():
      parts[name] = [_without_added(f, shadowed) for f in frames]
  superseded = pd.DataFrame(left, columns=["cell", "part", "old", "new"])
  asked = (*arms, *(e.label for e in adopt))
  hidden = _hidden_arms(superseded, asked, adopt, fmt)
  if not hidden.empty:
    logger.warning(
      "%d arms of %d superseded copies are missing from the copy read in "
      "their place, listed in hidden_arms.csv; those cells lack them in "
      "every table: %s",
      len(hidden),
      hidden[["part", "cell"]].drop_duplicates().shape[0],
      ", ".join(sorted(set(hidden["cell"].astype(str) + ":" + hidden["arm"]))),
    )
  if not superseded.empty:
    logger.info(
      "%d cells read from a declared rerun in place of the copy it supersedes",
      len(superseded),
    )
  reading = Collected(
    {}, pd.DataFrame(), fmt=fmt, arms=(*arms, *(e.label for e in adopt))
  )
  stacked = {
    name: reading.select(pd.concat(frames, ignore_index=True).infer_objects())
    if frames
    else pd.DataFrame()
    for name, frames in parts.items()
  }
  sources = pd.DataFrame(
    {
      "cell": [key for _, key, _ in read],
      "part": [label for label, _, _ in read],
      "source": [str(root) for _, _, root in read],
    }
  )
  collected = Collected(
    stacked,
    sources,
    superseded,
    fmt,
    tuple(arms),
    adopt=adopt,
    overlays=overlays,
    hidden=hidden,
    added=extra,
  )
  refused = _unadopted(collected)
  if not refused.empty:
    logger.warning(
      "%d cells hold an adopted decomposition but no score of its adopted "
      "training and are left out, listed in adoption_refused.csv; none is "
      "read with another training",
      len(refused),
    )
  gone = set(zip(refused["part"], refused["cell"], strict=True))

  def kept(frame: pd.DataFrame) -> pd.DataFrame:
    if not gone or "cell" not in frame.columns or "part" not in frame.columns:
      return frame
    pairs = zip(frame["part"], frame["cell"], strict=True)
    keep = [pair not in gone for pair in pairs]
    return cast("pd.DataFrame", frame[keep].reset_index(drop=True))

  collected = replace(
    collected,
    tables={name: collected.select(kept(f)) for name, f in stacked.items()},
    sources=kept(sources),
    refused=refused,
  )
  return _without_failed_rebuilds(collected, accept_rebuilds)


def rebuild_failures(arms: pd.DataFrame) -> pd.DataFrame:
  """The rebuilt vines whose rebuild check failed, one row per vine.

  Parameters
  ----------
  arms : pandas.DataFrame
      The collected ``arms`` table.

  Returns
  -------
  pandas.DataFrame
      ``part``, ``cell``, ``base`` (the rebuilt vine's label without its
      suffix), ``copula_backend`` and ``failed_on``, the labels whose
      check failed, comma-separated.
  """
  columns = ["part", "cell", "base", "copula_backend", "failed_on"]
  if arms.empty or "rebuild_check" not in arms.columns:
    return pd.DataFrame(columns=columns)
  frame = arms[arms["rebuild_check"].astype(str) == "fail"].copy()
  label = frame["decomposition"].astype(str)
  base = pd.Series(pd.NA, index=frame.index, dtype=object)
  for suffix in REBUILT_SUFFIXES:
    ends = label.str.endswith(suffix)
    base[ends] = label[ends].str.slice(stop=-len(suffix))
  frame = frame.assign(base=base)[base.notna()]
  if "part" not in frame.columns:
    frame["part"] = ""
  if "copula_backend" not in frame.columns:
    frame["copula_backend"] = ""
  if frame.empty:
    return pd.DataFrame(columns=columns)
  keys = ["part", "cell", "base", "copula_backend"]
  failed = (
    frame.groupby(keys, dropna=False)["decomposition"]
    .agg(lambda d: ",".join(sorted(set(d.astype(str)))))
    .rename("failed_on")
    .reset_index()
  )
  return cast("pd.DataFrame", failed[columns])


def _without_failed_rebuilds(
  collected: Collected, accepted: Collection[str]
) -> Collected:
  """``collected`` less every arm of a failed rebuild, listed as dropped."""
  failed = rebuild_failures(collected.tables.get("arms", pd.DataFrame()))
  stray = sorted(set(accepted) - set(failed["cell"].astype(str)))
  if stray:
    logger.warning(
      "--accept-refit names %d cells with no failed rebuild: %s",
      len(stray),
      ", ".join(stray),
    )
  failed = failed[~failed["cell"].astype(str).isin(set(accepted))]
  columns = ["part", "cell", "arm", "copula_backend", "reason"]
  if failed.empty:
    return replace(collected, dropped=pd.DataFrame(columns=columns))
  rows = [
    (r.part, r.cell, r.base + suffix, r.copula_backend, r.failed_on)
    for r in failed.itertuples(index=False)
    for suffix in REBUILT_SUFFIXES
  ]
  listed = pd.DataFrame(rows, columns=columns)
  listed["reason"] = "rebuild check failed on " + listed["reason"]
  frames = [
    f[_present_columns(f, ("part", "cell", "decomposition"))]
    for f in collected.tables.values()
    if not f.empty and {"cell", "decomposition"} <= set(f.columns)
  ]
  held = (
    pd.concat(frames, ignore_index=True)
    if frames
    else pd.DataFrame(columns=["part", "cell", "decomposition"])
  )
  if "part" not in held.columns:
    held["part"] = ""
  held = held.rename(columns={"decomposition": "arm"}).drop_duplicates()
  dropped = listed.merge(held, on=["part", "cell", "arm"], how="inner")
  dropped = dropped.sort_values(["part", "cell", "arm"]).reset_index(drop=True)
  logger.warning(
    "%d rebuilt vines failed their rebuild check; their -refit, -onedir and "
    "-orders arms are left out of every table, listed in dropped_arms.csv: "
    "%s",
    len(failed),
    ", ".join(sorted(failed["cell"].astype(str))),
  )
  tables = {
    name: frame
    if name == "arms"
    else _without_dropped(frame, dropped, None, None)
    for name, frame in collected.tables.items()
  }
  return replace(collected, tables=tables, dropped=dropped)


def _present_columns(frame: pd.DataFrame, columns: Sequence[str]) -> list[str]:
  """The entries of ``columns`` that ``frame`` has, in order."""
  return [c for c in columns if c in frame.columns]


def _without_dropped(
  frame: pd.DataFrame,
  dropped: pd.DataFrame,
  key: str | None,
  part: str | None,
) -> pd.DataFrame:
  """``frame`` less the rows of the arms ``dropped`` lists.

  A cell's own table (``key`` and ``part`` given) has no ``cell`` column
  to match on; a stacked one is matched on its ``part`` and ``cell``.
  """
  if frame.empty or "decomposition" not in frame.columns or dropped.empty:
    return frame
  mine = dropped
  marked = frame
  if key is not None:
    mine = dropped[(dropped["cell"] == key) & (dropped["part"] == part)]
    marked = frame.assign(cell=key, part=part)
  elif "cell" not in frame.columns:
    return frame
  elif "part" not in frame.columns:
    marked = frame.assign(part="")
  if mine.empty:
    return frame
  on = ["part", "cell", "arm"]
  if "copula_backend" in marked.columns and mine["copula_backend"].ne("").all():
    on.append("copula_backend")
  lost = mine[on].drop_duplicates().assign(_lost=True)
  probe = marked.assign(arm=marked["decomposition"].astype(str))[on]
  probe = probe.astype({c: str for c in on})
  lost = lost.astype({c: str for c in on})
  hit = probe.merge(lost, on=on, how="left")["_lost"].eq(True).to_numpy()
  kept = frame[~hit]
  return cast("pd.DataFrame", kept.reset_index(drop=True))


#: The arms whose scores depend on the margins alone or on them and the
#: chain's fit: equal in a cell and in a constant pass's copy of it unless
#: the copy was made from other margins.
_MARGIN_ARMS: tuple[str, ...] = ("chain", "independence")


def _scores_agree(cell: Path, copy: Path, fmt: str) -> bool:
  """Whether the copy's chain and independence scores are the cell's."""
  on = ["decomposition", "copula_backend", "k", "metric", "n_test"]
  mine = read_table(cell / "scores", fmt)
  theirs = read_table(copy / "scores", fmt)
  if mine.empty or theirs.empty:
    return False
  frames = [
    f[f["decomposition"].astype(str).isin(_MARGIN_ARMS)][[*on, "value"]]
    for f in (mine, theirs)
  ]
  both = frames[0].merge(frames[1], on=on, suffixes=("", "_copy"))
  if both.empty:
    return False
  a = both["value"].to_numpy(dtype=float)
  b = both["value_copy"].to_numpy(dtype=float)
  return bool(np.all(np.abs(a - b) <= 1e-9 * (1.0 + np.abs(a))))


def _overlays(
  chosen: dict[tuple[str, str], Path],
  layers: Sequence[Path],
  names: Sequence[str],
  replaced: set[tuple[Path, Path]],
  fmt: str,
) -> pd.DataFrame:
  """Each constant pass's copy of a cell, and whether it is read.

  See :func:`collect`'s ``constant``. A key two folders of one part hold
  is read from the one no ``supersede`` pair replaces.
  """
  columns = ["cell", "part", "source", "status"]
  found: dict[tuple[str, str], list[Path]] = {}
  for label, root in zip(names, layers, strict=True):
    cells = root / "cells"
    if not cells.is_dir():
      raise FileNotFoundError(
        f"a constant folder must hold a cells folder; got {root}"
      )
    for cell_dir in sorted(cells.iterdir()):
      if (cell_dir / "DONE").exists():
        found.setdefault((label, cell_dir.name), []).append(root)
  rows: list[dict[str, str]] = []
  for (label, key), held in found.items():
    kept = [
      root
      for root in held
      if not any((root, other) in replaced for other in held)
    ]
    if len(kept) != 1:
      raise ValueError(
        f"collect must read the constant copulas of cell {key} once in part "
        f"{label!r}; got them in {[str(r) for r in held]}, with no "
        "supersede pair saying which is read. Declare which supersedes the "
        "other (--supersede OLD=NEW)."
      )
    root = chosen.get((label, key))
    if root is None:
      status = "unheld"
    elif _scores_agree(root / "cells" / key, kept[0] / "cells" / key, fmt):
      status = "read"
    else:
      status = "stale"
    rows.append(
      {"cell": key, "part": label, "source": str(kept[0]), "status": status}
    )
  table = pd.DataFrame(rows, columns=columns)
  for status, what in (
    ("stale", "made from other margins than the cell read; not read"),
    ("unheld", "of cells no input holds; not read"),
  ):
    picked = table[table["status"] == status]
    if not picked.empty:
      logger.warning(
        "%d constant copies %s: %s",
        len(picked),
        what,
        ", ".join(sorted(picked["cell"].astype(str))),
      )
  return table


def _without_shadowed(
  frame: pd.DataFrame, overlaid: dict[tuple[str, str], Path]
) -> pd.DataFrame:
  """A cell's own constant rows dropped where a copy's are read instead."""
  if "_overlay" in frame.columns:
    return frame.drop(columns="_overlay")
  if not overlaid or frame.empty or "decomposition" not in frame.columns:
    return frame
  pairs = zip(frame["part"].astype(str), frame["cell"].astype(str), strict=True)
  shadowed = pd.Series([pair in overlaid for pair in pairs], index=frame.index)
  shadowed &= frame["decomposition"].astype(str) == CONSTANT
  return cast("pd.DataFrame", frame[~shadowed])


def _adopted_label(
  adopt: Sequence[Adopted], decomposition: str, d: int, part: str | None
) -> str | None:
  """The label read as ``decomposition``; see :meth:`Collected.adopted`."""
  for want_part, want_d in ((part, d), (part, None), (None, d), (None, None)):
    for entry in adopt:
      if (
        entry.decomposition == decomposition
        and entry.part == want_part
        and entry.d == want_d
      ):
        return entry.label
  return None


def _added_cells(
  chosen: dict[tuple[str, str], Path],
  roots: Sequence[Path],
  labels: Sequence[str] | None,
  fmt: str,
) -> pd.DataFrame:
  """Each cell of a root arms were added into, and whether it is read.

  See :func:`collect`'s ``added``. A cell's ``arms`` are the labels its
  ``scores`` hold, and its ``margins`` those its ``arms`` rows record.
  """
  columns = ["cell", "part", "source", "status", "arms", "margins"]
  names = [""] * len(roots) if labels is None else list(labels)
  if len(names) != len(roots):
    raise ValueError(
      f"added_labels must give one label per added root; got {len(names)} "
      f"for {len(roots)}"
    )
  rows: list[dict[str, str]] = []
  seen: dict[tuple[str, str], Path] = {}
  for label, root in zip(names, roots, strict=True):
    cells = Path(root) / "cells"
    if not cells.is_dir():
      raise FileNotFoundError(
        f"an added root must hold a cells folder; got {root}"
      )
    for cell_dir in sorted(cells.iterdir()):
      if not (cell_dir / "DONE").exists():
        continue
      key = (label, cell_dir.name)
      if key in seen:
        raise ValueError(
          f"collect must read the added arms of cell {cell_dir.name} once in "
          f"part {label!r}; got them in {seen[key]} and {root}. Leave one "
          "root out."
        )
      seen[key] = Path(root)
      scores = read_table(cell_dir / "scores", fmt)
      arms = read_table(cell_dir / "arms", fmt)
      held = (
        sorted(set(scores["decomposition"].astype(str)))
        if "decomposition" in scores.columns
        else []
      )
      margins = (
        sorted(set(arms["margins"].dropna().astype(str)))
        if "margins" in arms.columns
        else []
      )
      rows.append(
        {
          "cell": cell_dir.name,
          "part": label,
          "source": str(root),
          "status": "read" if key in chosen else "unheld",
          "arms": ",".join(held),
          "margins": ",".join(margins),
        }
      )
  table = pd.DataFrame(rows, columns=columns)
  unheld = table[table["status"] == "unheld"]
  if not unheld.empty:
    logger.warning(
      "%d added cells of keys no input holds; not read: %s",
      len(unheld),
      ", ".join(sorted(unheld["cell"].astype(str))),
    )
  return table


def _without_added(
  frame: pd.DataFrame, shadowed: dict[tuple[str, str], set[str]]
) -> pd.DataFrame:
  """A cell's own rows dropped where its added copy holds their label."""
  if "_added" in frame.columns:
    return frame.drop(columns="_added")
  if not shadowed or frame.empty or "decomposition" not in frame.columns:
    return frame
  rows = zip(
    frame["part"].astype(str),
    frame["cell"].astype(str),
    frame["decomposition"].astype(str),
    strict=True,
  )
  drop = [label in shadowed.get((p, c), set()) for p, c, label in rows]
  return cast("pd.DataFrame", frame[~np.asarray(drop, dtype=bool)])


def _hidden_arms(
  superseded: pd.DataFrame,
  asked: Sequence[str],
  adopt: Sequence[Adopted],
  fmt: str,
) -> pd.DataFrame:
  """The arms read that a superseded copy holds and the copy read lacks.

  Those are the asked-for arms, the constant copulas and every arm read
  unasked (:data:`BASE_ARMS`), such as recal, except a decomposition whose
  adopted training is read in its place at the cell's ``d``, as the
  study's own vine is where ``vine-folds10`` is adopted.
  """
  columns = ["cell", "part", "old", "new", "arm"]
  rows: list[dict[str, str]] = []
  entries = zip(
    superseded["cell"].astype(str),
    superseded["part"].astype(str),
    superseded["old"].astype(str),
    superseded["new"].astype(str),
    strict=True,
  )
  for cell, part, old, new in entries:
    labels = []
    for root in (old, new):
      scores = read_table(Path(root) / "cells" / cell / "scores", fmt)
      if scores.empty:
        labels.append(set())
        continue
      d = int(scores["d"].iloc[0])
      unasked = {
        arm
        for arm in BASE_ARMS
        if _adopted_label(adopt, arm, d, part or None) is None
      }
      wanted = {*asked, *unasked, CONSTANT}
      held = scores[scores["decomposition"].astype(str).isin(wanted)]
      labels.append(
        set(
          held["decomposition"].astype(str)
          + ":"
          + held["copula_backend"].astype(str)
        )
      )
    rows.extend(
      {"cell": cell, "part": part, "old": old, "new": new, "arm": arm}
      for arm in sorted(labels[0] - labels[1])
    )
  return pd.DataFrame(rows, columns=columns)


def _unadopted(collected: Collected) -> pd.DataFrame:
  """The cells that hold an adopted decomposition but no score of its label.

  A cell holds a decomposition when its scores or its ``arms`` table, done
  or pending, name it in any training; the TLL vine is no training of it.
  """
  columns = ["cell", "part", "d", "expected"]
  expected = collected.expected_labels()
  cells = collected.tables.get("cells", pd.DataFrame())
  if not expected or cells.empty:
    return pd.DataFrame(columns=columns)
  scored: set[tuple[str, str, str]] = set()
  holds: set[tuple[str, str, str]] = set()
  for name in ("scores", "arms"):
    frame = collected.tables.get(name, pd.DataFrame())
    if frame.empty or "decomposition" not in frame.columns:
      continue
    tll = (
      frame["copula_backend"] == _TLL
      if "copula_backend" in frame.columns
      else pd.Series(False, index=frame.index)
    )
    rows = frame[frame["decomposition"].notna() & ~tll]
    for part, cell, label in zip(
      rows["part"].astype(str),
      rows["cell"].astype(str),
      rows["decomposition"].astype(str),
      strict=True,
    ):
      holds.add((part, cell, label.partition("-")[0]))
      if name == "scores":
        scored.add((part, cell, label))
  out = []
  for part, cell, d in cells[["part", "cell", "d"]].itertuples(index=False):
    for name, label in expected.get((str(part), str(cell)), {}).items():
      held = (str(part), str(cell), name) in holds
      if held and (str(part), str(cell), label) not in scored:
        out.append({"cell": cell, "part": part, "d": int(d), "expected": label})
  return pd.DataFrame(out, columns=columns)


def pending_arms(collected: Collected) -> pd.DataFrame:
  """Every arm a collected cell holds as pending, one row per cell and arm.

  Parameters
  ----------
  collected : Collected
      The finished cells.

  Returns
  -------
  pandas.DataFrame
      The ``arms`` rows whose status is ``pending``: the cell, its axes,
      ``decomposition`` and ``copula_backend``. Empty when none is, or the
      cells predate the ``arms`` table.
  """
  arms = collected.tables.get("arms", pd.DataFrame())
  if arms.empty or "status" not in arms.columns:
    return pd.DataFrame()
  pending = arms[arms["status"] == "pending"]
  drop = [
    c
    for c in ("commit", "uncommitted", "device", "device_name", "finished")
    if c in pending.columns
  ]
  return cast("pd.DataFrame", pending.drop(columns=drop).reset_index(drop=True))


#: The commit recorded for a row written before arms recorded theirs.
UNKNOWN_COMMIT = "unknown"
#: The axes the commits are listed by: a study may take one backend's cells
#: at one ``d`` from two commits, such as TabICL at ``d = 10`` in S1.
_COMMIT_AXES: tuple[str, ...] = ("part", "backend", "d", "n")
#: The columns of an ``arms`` row that name the arm.
_ARM_COLUMNS: tuple[str, ...] = ("decomposition", "copula_backend")


def cell_commits(collected: Collected) -> pd.DataFrame:
  """Which commit wrote the rows read, by part, backend, ``d`` and ``n``.

  Nothing in the summary requires one commit per study, part, backend or
  ``d``: cells are read by key, and two runs of one signature at two
  commits are read alike. This table is what makes such a mix visible.

  Parameters
  ----------
  collected : Collected
      The finished cells, with their ``arms`` tables.

  Returns
  -------
  pandas.DataFrame
      One row per part, backend, ``d``, ``n``, ``source`` and commit:
      ``source`` is ``cell`` for the arms a cell was computed with and
      ``added`` for those added to it later; ``cells`` counts the cells and
      ``arms`` lists the labels. A cell without an ``arms`` table, or an
      arm without a commit, reads as :data:`UNKNOWN_COMMIT`.
  """
  cells = collected.tables.get("cells", pd.DataFrame())
  columns = [*_COMMIT_AXES, "source", "commit", "cells", "arms"]
  if cells.empty:
    return pd.DataFrame(columns=columns)
  axes = cells[_present(cells, ("cell", *_COMMIT_AXES))]
  axes = axes.drop_duplicates(_present(cells, ("cell", "part")))
  arms = collected.tables.get("arms", pd.DataFrame())
  keys = [k for k in _present(cells, ("cell", "part")) if k in arms.columns]
  if arms.empty or "commit" not in arms.columns:
    done = axes.assign(source="cell", commit=None, decomposition="")
  else:
    status = arms.get("status", pd.Series("done", index=arms.index))
    done = arms[status == "done"]
    added = done.get("added", pd.Series(False, index=done.index))
    done = done.assign(
      source=np.where(added.eq(True), "added", "cell"),
    )[[*keys, "source", "commit", *_present(done, _ARM_COLUMNS)]]
    done = axes.merge(done, on=keys, how="left")
    done["source"] = done["source"].fillna("cell")
  done = done.assign(
    commit=done["commit"].where(
      done["commit"].notna() & (done["commit"] != ""), UNKNOWN_COMMIT
    ),
    decomposition=_stored_labels(collected, done),
  )
  by = [*_present(done, _COMMIT_AXES), "source", "commit"]
  out = cast(
    "pd.DataFrame",
    done.groupby(by, as_index=False, dropna=False, sort=True).agg(
      cells=("cell", "nunique"),
      arms=(
        "decomposition",
        lambda d: ",".join(sorted({str(v) for v in d if str(v)})),
      ),
    ),
  )
  return out


def _stored_labels(collected: Collected, frame: pd.DataFrame) -> pd.Series:
  """Each row's arm label as its cell stores it, not as the summary reads it.

  :meth:`Collected.select` reads an adopted training under its
  decomposition's name, so a commit listed against ``vine`` would not say
  whether the study's training or the adopted one was computed there. The
  TLL vine keeps the ``vine`` label, as on disk.
  """
  label = frame["decomposition"].fillna("").astype(str).to_numpy(dtype=object)
  expected = collected.expected_labels()
  if not expected or "cell" not in frame.columns:
    return pd.Series(label, index=frame.index)
  parts = (
    frame["part"].astype(str)
    if "part" in frame.columns
    else pd.Series("", index=frame.index)
  )
  where = parts + "/" + frame["cell"].astype(str)
  tll = (
    frame["copula_backend"].to_numpy() == _TLL
    if "copula_backend" in frame.columns
    else np.zeros(len(frame), dtype=bool)
  )
  for name in ADOPTABLE:
    wanted = where.map(
      {f"{p}/{c}": d[name] for (p, c), d in expected.items() if name in d}
    )
    here = (label == name) & wanted.notna().to_numpy() & ~tll
    label = np.where(here, wanted.to_numpy(dtype=object), label)
  return pd.Series(label, index=frame.index)


def _present(frame: pd.DataFrame, columns: Sequence[str]) -> list[str]:
  """The entries of ``columns`` that ``frame`` has, in order."""
  return [c for c in columns if c in frame.columns]


def log_mean_exp(values: np.ndarray) -> np.ndarray:
  """The log of the mean of ``exp(values)`` over the first axis, stably.

  Parameters
  ----------
  values : numpy.ndarray, shape (k, m)
      Log values, one row per mixture member.

  Returns
  -------
  numpy.ndarray, shape (m,)
      The log of the equal-weight mixture; ``-inf`` where every member is.
  """
  top = values.max(axis=0)
  safe = np.where(np.isfinite(top), top, 0.0)
  with np.errstate(divide="ignore"):
    return safe + np.log(np.exp(values - safe).mean(axis=0))


#: The pointwise columns of the two divergences.
_RATIOS: dict[str, str] = {"kl": "log_ratio", "copula_kl": "copula_log_ratio"}


def _arm_ratios(
  pointwise: pd.DataFrame,
) -> dict[tuple[str, str], dict[str, np.ndarray]]:
  """Each arm's full-mixture log ratios, by (decomposition, copula backend)."""
  arms: dict[tuple[str, str], dict[str, np.ndarray]] = {}
  ordered = pointwise.sort_values(["member", "test_index"])
  for group, frame in ordered.groupby(
    ["decomposition", "copula_backend"], sort=True
  ):
    names = cast("tuple[str, str]", group)
    k = int(frame["member"].max()) + 1
    arms[(str(names[0]), str(names[1]))] = {
      metric: log_mean_exp(frame[column].to_numpy(dtype=float).reshape(k, -1))
      for metric, column in _RATIOS.items()
    }
  return arms


#: The lag of the Newey-West error of one forecasting series' mean over its
#: test days: a week, as the plan's feature-transform pilot. Successive
#: one-step forecasts share most of their history, so their log ratios are
#: autocorrelated and the plain error over the days is too small.
SERIES_SE_LAG = 7

#: The setting whose test points are successive days of one series.
_FORECASTING = "forecasting"


def newey_west_se(values: np.ndarray, lag: int = SERIES_SE_LAG) -> float:
  """The Newey-West standard error of the mean of a series.

  Parameters
  ----------
  values : numpy.ndarray, shape (m,)
      The series, in time order.
  lag : int, default=SERIES_SE_LAG
      The largest lag whose autocovariance enters, with Bartlett weights.

  Returns
  -------
  float
      The error; ``nan`` for fewer than two values.
  """
  x = np.asarray(values, dtype=float)
  m = x.shape[0]
  if m < 2:
    return math.nan
  centered = x - x.mean()
  variance = float(centered @ centered) / m
  for k in range(1, min(lag, m - 1) + 1):
    weight = 1.0 - k / (lag + 1.0)
    variance += 2.0 * weight * float(centered[k:] @ centered[:-k]) / m
  return math.sqrt(max(variance, 0.0) / m)


def _test_point_se(values: np.ndarray, forecasting: bool) -> float:
  """One replicate's error of a mean over its test points.

  The points of a forecasting cell are the days of one series, so the error
  is :func:`newey_west_se`'s; elsewhere they are independent draws.
  """
  if forecasting:
    return newey_west_se(values)
  m = values.shape[0]
  return float(values.std(ddof=1) / np.sqrt(m)) if m > 1 else math.nan


def _forecasting_cells(collected: Collected) -> set[str]:
  """The keys of the collected cells in the forecasting setting."""
  cells = collected.tables.get("cells", pd.DataFrame())
  if cells.empty or "setting" not in cells.columns:
    return set()
  return set(cells.loc[cells["setting"] == _FORECASTING, "cell"].astype(str))


def series_errors(collected: Collected) -> pd.DataFrame:
  """Each forecasting cell's arms' test-point errors, Newey-West.

  A forecasting cell's scores carry the plain error over their test days,
  which treats the days as independent; this is the error of the same
  means with their autocorrelation, at :data:`SERIES_SE_LAG`.

  Parameters
  ----------
  collected : Collected
      The cells, whose folders hold their ``pointwise`` tables.

  Returns
  -------
  pandas.DataFrame
      One row per forecasting cell, arm and metric: ``cell``, ``part``,
      ``decomposition``, ``copula_backend``, ``metric``, ``n_test`` and
      ``se``, the error of the full mixture's divergence over the full test
      design. Empty when no forecasting cell has a ``pointwise`` table.
  """
  forecasting = _forecasting_cells(collected)
  columns = [
    "cell",
    "part",
    "decomposition",
    "copula_backend",
    "metric",
    "n_test",
    "se",
  ]
  rows: list[dict[str, object]] = []
  for key, part, source in collected.sources[
    ["cell", "part", "source"]
  ].itertuples(index=False):
    if str(key) not in forecasting:
      continue
    pointwise = collected.read_pointwise(str(key), str(part), Path(str(source)))
    pointwise = collected.select(pointwise, part=part)
    for (decomposition, backend), ratios in _arm_ratios(pointwise).items():
      for metric, values in ratios.items():
        rows.append(
          {
            "cell": key,
            "part": part,
            "decomposition": decomposition,
            "copula_backend": backend,
            "metric": metric,
            "n_test": values.shape[0],
            "se": newey_west_se(values),
          }
        )
  return pd.DataFrame(rows, columns=columns)


def pointwise_pairs(collected: Collected) -> pd.DataFrame:
  """Paired differences within each cell, with their test-point errors.

  Two arms of one cell are scored on the same test points, so the
  difference of their divergences is the mean of a pointwise difference,
  and its standard error over the points is the error of one replicate.
  Every arm is paired with the independence copula, and each chain with the
  vine of the same copula backend.

  Parameters
  ----------
  collected : Collected
      The cells, whose folders hold their ``pointwise`` tables.

  Returns
  -------
  pandas.DataFrame
      One row per cell, pair and metric: ``cell``, ``part``, ``arm_a`` and
      ``arm_b`` as ``decomposition:copula_backend``, ``metric``, ``n_test``,
      ``diff_mean`` -- the divergence of ``a`` less that of ``b`` -- and
      ``diff_se``, Newey-West in a forecasting cell, whose test points are
      the days of one series (:func:`newey_west_se`). Empty when no cell
      has a ``pointwise`` table.
  """
  forecasting = _forecasting_cells(collected)
  rows: list[dict[str, object]] = []
  for key, part, source in collected.sources[
    ["cell", "part", "source"]
  ].itertuples(index=False):
    pointwise = collected.read_pointwise(str(key), str(part), Path(str(source)))
    pointwise = collected.select(pointwise, part=part)
    if pointwise.empty:
      continue
    arms = _arm_ratios(pointwise)
    pairs = [
      (a, b)
      for a in arms
      for b in arms
      if (b[0] == "independence" and a[0] != "independence")
      or (a[0] == "chain" and b[0] == "vine" and a[1] == b[1])
    ]
    for a, b in pairs:
      for metric in _RATIOS:
        # KL(a) - KL(b) is the mean of the log ratio of b less that of a.
        diff = arms[b][metric] - arms[a][metric]
        m = diff.shape[0]
        rows.append(
          {
            "cell": key,
            "part": part,
            "arm_a": f"{a[0]}:{a[1]}",
            "arm_b": f"{b[0]}:{b[1]}",
            "metric": metric,
            "n_test": m,
            "diff_mean": float(diff.mean()),
            "diff_se": _test_point_se(diff, str(key) in forecasting),
          }
        )
  return pd.DataFrame(rows)


#: A replicate's mass is kept only if the effective sample size of its
#: importance ratios is at least this share of the test points: the rule of
#: the November mass study (E12), whose poor fits put mass where the truth
#: rarely samples, so that a few points carry most of the weight.
MIN_ESS_SHARE = 0.1


def _mass_row(
  log_ratio: np.ndarray, control: np.ndarray | None
) -> dict[str, float]:
  """Mass and ESS share from copula log ratios, and the controlled mass.

  ``control`` is a chain's copula log ratio at the same points: its ratio
  has mean one, so it serves as a control variate for the mass. The plain
  mean carries no test-point error: the ratios are skewed, a few points
  carry much of the mean, and its sample error understates the spread over
  test designs.
  """
  w = np.exp(log_ratio)
  m = w.shape[0]
  row = {
    "mass": float(w.mean()),
    "ess_share": float(w.sum() ** 2 / (m * np.square(w).sum())),
    "mass_cv": math.nan,
    "mass_cv_se": math.nan,
  }
  if control is not None:
    v = np.exp(control)
    # A constant control explains nothing; its sample variance is rounding
    # noise rather than zero, and a slope over it would be arbitrary.
    var = float(v.var(ddof=1)) if np.ptp(v) > 0 else 0.0
    beta = float(np.cov(w, v, ddof=1)[0, 1] / var) if var > 0 else 0.0
    adjusted = w - beta * (v - 1.0)
    row["mass_cv"] = float(adjusted.mean())
    row["mass_cv_se"] = float(adjusted.std(ddof=1) / math.sqrt(m))
  return row


def pointwise_masses(collected: Collected) -> pd.DataFrame:
  """The total mass of every fitted copula, by importance sampling.

  The test points are draws from the truth, so their true transforms are
  draws from the true copula, and the mean of ``c_hat / c`` over them --
  the exponential of the stored copula log ratio, ``log c_hat - log c`` --
  estimates the integral of ``c_hat``. A vine member is not normalized for
  ``d >= 3``, and its divergence is understated by the log of its mass; a
  chain is, and its mass is a control at 1. The mixture's mass is the mean
  of its members'.

  A constant copula (:data:`CONSTANT`) is a density and gets no row.

  The same mass is also estimated with the cell's chain mixture on the same
  copula backend (any chain for the independence copula) as a control
  variate: ``mean(w - beta (w_chain - 1))``, ``beta`` the regression
  coefficient of ``w`` on ``w_chain``, since the chain's ratio has mean one.
  A cell without a chain has no such estimate.

  Parameters
  ----------
  collected : Collected
      The cells, whose folders hold their ``pointwise`` tables.

  Returns
  -------
  pandas.DataFrame
      One row per cell (and ``part``), arm and member -- ``member`` a
      number, or ``"mixture"`` for the full mixture --: ``mass``, the
      plain mean over the test points, ``mass_cv`` and ``mass_cv_se``
      with the control variate, ``ess_share``, ``(sum w)^2 / (m sum w^2)``
      of the ratios ``w``, and ``estimable``, whether it reaches
      :data:`MIN_ESS_SHARE`. The three estimates are ``nan`` where it does
      not: such a unit's mass is not estimable.
  """
  rows: list[dict[str, object]] = []
  for key, part, source in collected.sources[
    ["cell", "part", "source"]
  ].itertuples(index=False):
    pointwise = collected.read_pointwise(str(key), str(part), Path(str(source)))
    pointwise = collected.select(pointwise, part=part)
    if pointwise.empty:
      continue
    ordered = pointwise.sort_values(["member", "test_index"])
    arms: dict[tuple[str, str], np.ndarray] = {}
    for group, frame in ordered.groupby(
      ["decomposition", "copula_backend"], sort=True
    ):
      names = cast("tuple[str, str]", group)
      if str(names[0]) == CONSTANT:
        continue
      k = int(frame["member"].max()) + 1
      ratios = frame["copula_log_ratio"].to_numpy(dtype=float).reshape(k, -1)
      arms[(str(names[0]), str(names[1]))] = ratios
    chains = {b: log_mean_exp(r) for (d, b), r in arms.items() if d == "chain"}
    for (decomposition, backend), ratios in arms.items():
      control = chains.get(backend)
      if control is None and chains and decomposition == "independence":
        control = next(iter(chains.values()))
      k = ratios.shape[0]
      members: list[tuple[str, np.ndarray]] = [
        (str(j), ratios[j]) for j in range(k)
      ]
      members.append(("mixture", log_mean_exp(ratios)))
      for member, ratio in members:
        rows.append(
          {
            "cell": key,
            "part": part,
            "decomposition": decomposition,
            "copula_backend": backend,
            "member": member,
            "k": k,
            **_mass_row(ratio, control),
          }
        )
  frame = pd.DataFrame(rows)
  if not frame.empty:
    frame["estimable"] = frame["ess_share"] >= MIN_ESS_SHARE
    # Below the ESS rule the sample mean is set by a handful of points, so
    # it is no estimate of the mass and is withheld rather than reported.
    estimates = ["mass", "mass_cv", "mass_cv_se"]
    frame[estimates] = frame[estimates].where(frame["estimable"])
  return frame


#: How far inside the unit interval a test point's transforms must lie to
#: count as unclipped: the clamp of the chain's and the vine's pair copulas,
#: their controls' default, where the constant copulas clamp too. A point
#: with a coordinate outside ``[CLIP_EPS, 1 - CLIP_EPS]`` is scored at a
#: moved argument by every copula of its cell.
CLIP_EPS: float = FitControlsRosenblattBicop.eps


#: The constant copulas' copula backends on the margins' transforms, whose
#: ``pointwise`` rows flag the clipped test points; a recalibrated arm's
#: flags are those of its own transforms.
_FLAGGED_BACKENDS: tuple[str, ...] = ("vine", "gaussian", "tll-vine")


def _constant_flags(pointwise: pd.DataFrame) -> np.ndarray | None:
  """The constant copulas' ``clipped`` flags by ``test_index``, if stored."""
  if pointwise.empty or "clipped" not in pointwise.columns:
    return None
  rows = pointwise[
    (pointwise["decomposition"].astype(str) == CONSTANT)
    & pointwise["copula_backend"].astype(str).isin(_FLAGGED_BACKENDS)
    & (pointwise["member"] == 0)
  ]
  rows = rows.dropna(subset=["clipped"]).drop_duplicates("test_index")
  if rows.empty:
    return None
  index = rows["test_index"].to_numpy(dtype=int)
  flags = np.zeros(int(index.max()) + 1, dtype=bool)
  flags[index] = rows["clipped"].to_numpy(dtype=bool)
  return flags


def _clipped_fitted(
  source: Path,
  key: str,
  fmt: str,
  eps: float,
  pointwise: pd.DataFrame | None = None,
) -> np.ndarray | None:
  """Whether each test point's fitted transforms leave ``[eps, 1 - eps]``.

  Indexed by ``test_index``: at :data:`CLIP_EPS`, the constant copulas'
  ``clipped`` flags in ``pointwise`` where the cell holds them, and
  otherwise the ``u_<j>`` columns of the cell's ``points`` table; ``None``
  for a cell with neither.
  """
  if pointwise is None:
    pointwise = read_table(source / "cells" / key / "pointwise", fmt)
  flags = _constant_flags(pointwise) if eps == CLIP_EPS else None
  points = read_table(source / "cells" / key / "points", fmt)
  columns = [c for c in points.columns if re.fullmatch(r"u_\d+", str(c))]
  if points.empty or not columns:
    return flags
  u = points[columns].to_numpy(dtype=float)
  index = points["test_index"].to_numpy(dtype=int)
  clipped = np.zeros(int(index.max()) + 1, dtype=bool)
  clipped[index] = ((u < eps) | (u > 1.0 - eps)).any(axis=1)
  if flags is None:
    return clipped
  if not np.array_equal(flags, clipped):
    logger.warning(
      "cell %s: the constant copulas' clip flags and its points' "
      "transforms disagree; the flags are read",
      key,
    )
  return flags


def clipped_points(collected: Collected, eps: float = CLIP_EPS) -> pd.DataFrame:
  """Each cell's test points with a fitted transform outside the interval.

  Parameters
  ----------
  collected : Collected
      The cells, whose folders hold their ``points`` tables.
  eps : float, default=CLIP_EPS
      A point is clipped where a coordinate of its margins' transform is
      below ``eps`` or above ``1 - eps``.

  Returns
  -------
  pandas.DataFrame
      One row per cell (and ``part``) whose constant copulas flag the
      clipped points or whose ``points`` table holds the transforms
      (``u_<j>``): ``n_test`` and ``clipped_fitted``, the number of its
      test points that are clipped.
  """
  rows: list[dict[str, object]] = []
  for key, part, source in collected.sources[
    ["cell", "part", "source"]
  ].itertuples(index=False):
    folder = Path(str(source))
    stored = collected.read_pointwise(str(key), str(part), folder)
    clipped = _clipped_fitted(folder, str(key), collected.fmt, eps, stored)
    if clipped is None:
      continue
    rows.append(
      {
        "cell": key,
        "part": part,
        "n_test": int(clipped.shape[0]),
        "clipped_fitted": int(clipped.sum()),
      }
    )
  return pd.DataFrame(
    rows, columns=["cell", "part", "n_test", "clipped_fitted"]
  )


def first_member_ratios(
  collected: Collected, arms: pd.DataFrame, eps: float = CLIP_EPS
) -> dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]]:
  """Some arms' first member's joint log ratios, with their cell's clip flags.

  What a comparison across two cells of one test design needs to drop the
  test points either of them clipped (:func:`clipped_points`), each cell
  having margins of its own.

  Parameters
  ----------
  collected : Collected
      The cells of one part, whose folders hold their ``points`` and
      ``pointwise`` tables.
  arms : pandas.DataFrame
      The arms wanted, one row each: ``cell``, ``decomposition`` as read
      (:meth:`Collected.select`) and ``copula_backend``.
  eps : float, default=CLIP_EPS
      As in :func:`clipped_points`.

  Returns
  -------
  dict
      By ``(cell, decomposition, copula_backend)``, the log ratios of the
      arm's first member and whether each point is clipped, both by
      ``test_index``. An arm without ``pointwise`` rows, or of a cell
      without the transforms, has no entry.
  """
  names = ["cell", "decomposition", "copula_backend"]
  wanted: dict[str, set[tuple[str, str]]] = {}
  for cell, decomposition, backend in arms[names].itertuples(index=False):
    wanted.setdefault(str(cell), set()).add((str(decomposition), str(backend)))
  out: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] = {}
  for key, part, source in collected.sources[
    ["cell", "part", "source"]
  ].itertuples(index=False):
    asked = wanted.get(str(key))
    if asked is None:
      continue
    folder = Path(str(source))
    stored = collected.read_pointwise(str(key), str(part), folder)
    clipped = _clipped_fitted(folder, str(key), collected.fmt, eps, stored)
    if clipped is None:
      continue
    pointwise = collected.select(stored, part=part)
    if pointwise.empty:
      continue
    first = pointwise[pointwise["member"] == 0].sort_values("test_index")
    for decomposition, backend in sorted(asked):
      frame = first[
        (first["decomposition"] == decomposition)
        & (first["copula_backend"] == backend)
      ]
      if frame.empty:
        continue
      index = frame["test_index"].to_numpy(dtype=int)
      out[(str(key), decomposition, backend)] = (
        frame["log_ratio"].to_numpy(dtype=float),
        clipped[index],
      )
  return out


def unclipped_divergences(
  collected: Collected, eps: float = CLIP_EPS
) -> pd.DataFrame:
  """Each arm's joint divergence without its cell's clipped test points.

  A test point is dropped where its margins' transform has a coordinate
  outside ``[eps, 1 - eps]`` (:func:`clipped_points`), and the same points
  are dropped for every arm of the cell, so that two arms stay paired on
  one design. The divergence is the full mixture's, as the ``scores``
  table's at its largest ``k`` and ``n_test``: the negated mean of the
  log-mean-exp of the members' joint log ratios, over the points kept.

  Parameters
  ----------
  collected : Collected
      The cells, whose folders hold their ``points`` and ``pointwise``
      tables.
  eps : float, default=CLIP_EPS
      As in :func:`clipped_points`.

  Returns
  -------
  pandas.DataFrame
      One row per cell (and ``part``) and arm: ``decomposition``,
      ``copula_backend``, ``n_test``, ``n_kept`` and ``value``, the joint
      divergence over the ``n_kept`` points. A cell without the
      transforms in its ``points`` table, or without a ``pointwise``
      table, has no row.
  """
  columns = [
    "cell",
    "part",
    "decomposition",
    "copula_backend",
    "n_test",
    "n_kept",
    "value",
  ]
  rows: list[dict[str, object]] = []
  for key, part, source in collected.sources[
    ["cell", "part", "source"]
  ].itertuples(index=False):
    folder = Path(str(source))
    stored = collected.read_pointwise(str(key), str(part), folder)
    clipped = _clipped_fitted(folder, str(key), collected.fmt, eps, stored)
    if clipped is None:
      continue
    pointwise = collected.select(stored, part=part)
    if pointwise.empty:
      continue
    ordered = pointwise.sort_values(["member", "test_index"])
    for group, frame in ordered.groupby(
      ["decomposition", "copula_backend"], sort=True
    ):
      names = cast("tuple[str, str]", group)
      k = int(frame["member"].max()) + 1
      ratios = frame["log_ratio"].to_numpy(dtype=float).reshape(k, -1)
      index = frame.loc[frame["member"] == 0, "test_index"].to_numpy(dtype=int)
      keep = ~clipped[index]
      mixture = log_mean_exp(ratios)[keep]
      rows.append(
        {
          "cell": key,
          "part": part,
          "decomposition": str(names[0]),
          "copula_backend": str(names[1]),
          "n_test": int(index.shape[0]),
          "n_kept": int(keep.sum()),
          "value": float(-mixture.mean()) if keep.any() else math.nan,
        }
      )
  return pd.DataFrame(rows, columns=columns)
