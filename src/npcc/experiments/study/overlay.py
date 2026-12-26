"""Overlay arms added into another root on the cells they were added to.

``python -m npcc.experiments.study.overlay --in RUN --added INTO --out NEW
[--arm vine-onedir] [--file recal_pits.npz] [--format csv]`` writes, for
every cell finished in both ``RUN`` and ``INTO`` -- the root
:func:`~npcc.experiments.study.runner.add_arms` wrote with ``into`` --, a
copy of ``RUN``'s cell under ``NEW/cells/<key>`` with the rows of the
named arms from ``INTO`` merged into its tables and the named files copied
from ``INTO``, its ``DONE`` marker last. A summary then reads ``NEW`` in
place of ``RUN``'s copy with ``--in RUN --in NEW --supersede RUN=NEW``,
the overlaid arms by label (``--arm vine-onedir``).

**What comes from where.** Every arm ``RUN`` stored and no ``--arm``
names is read as it stored it -- the averaged vine, the chain and the
rest -- and every file of its cell that no ``--file`` names is ``RUN``'s.
From ``INTO`` come the named arms' rows and the named files: by default
the vine's one-direction output and the recalibrated PITs. A named arm
``RUN`` also holds is replaced, never merged: its rows in every table are
``INTO``'s alone. S3 d = 3 names ``--arm vine-onedir --arm recal --file
recal_pits.npz --file copula_data.npz``, so that the recal arm and the
transforms ``V`` its constant copulas are fitted on come from one fit, on
the margins whose transforms ``copula_data.npz`` holds. What else
``INTO`` holds, such as the rebuilt vine (``vine-refit``), stays there,
read by nobody but a check.

**Cells left out.** A key ``INTO`` did not finish (refused by the refit
check, or not yet run) is not written, and the summary reads ``RUN``'s
copy, without the overlaid arms; so is a key ``RUN`` did not finish, and
so is a key whose ``INTO`` cell lacks a named file or holds no finished
row of a named arm in its ``arms`` table, so that no cell mixes an arm of
one fit with a file of another. A key already finished in ``NEW`` is
left as it is, so the command can be run again as ``INTO`` fills.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from npcc.experiments._study import read_table, replace_text, write_table

__all__ = [
  "ARMS",
  "FILES",
  "RECORD",
  "TABLES",
  "Overlaid",
  "main",
  "overlay_added",
  "runs_copied",
]

logger = logging.getLogger(__name__)

#: The arms overlaid by default: the vine's one-direction output.
ARMS: tuple[str, ...] = ("vine-onedir",)
#: The files copied by default: the recalibrated PITs.
FILES: tuple[str, ...] = ("recal_pits.npz",)
#: The record an overlay root keeps of the roots it was written from.
RECORD = "overlay.json"
#: The tables an arm's rows are merged into, ``arms`` last.
TABLES: tuple[str, ...] = ("pointwise", "members", "scores", "timing", "arms")


@dataclass(frozen=True)
class Overlaid:
  """What :func:`overlay_added` did.

  Attributes
  ----------
  written : tuple of str
      The keys written.
  kept : tuple of str
      The keys already finished in the output, left as they are.
  left_out : dict of str to str
      Each key of the added root not written, with the reason.
  """

  written: tuple[str, ...] = ()
  kept: tuple[str, ...] = ()
  left_out: dict[str, str] = field(default_factory=dict)


def _overlay_cell(
  source: Path,
  added: Path,
  dest: Path,
  fmt: str,
  arms: Sequence[str],
  files: Sequence[str],
) -> None:
  """Write ``source``'s cell into ``dest`` with ``added``'s arms and files."""
  if dest.exists():
    shutil.rmtree(dest)
  shutil.copytree(source, dest, ignore=shutil.ignore_patterns("DONE", ".*"))
  for name in TABLES:
    old = read_table(source / name, fmt)
    new = read_table(added / name, fmt)
    if not new.empty and "decomposition" in new.columns:
      new = new[new["decomposition"].astype(str).isin(arms)]
    else:
      new = new.iloc[0:0]
    if not old.empty and "decomposition" in old.columns:
      old = old[~old["decomposition"].astype(str).isin(arms)]
    write_table(pd.concat([old, new], ignore_index=True), dest / name, fmt)
  for name in files:
    shutil.copy2(added / name, dest / name)
  replace_text(dest / "DONE", "")


def _unfinished_arms(cell: Path, fmt: str, arms: Sequence[str]) -> list[str]:
  """The named arms of which ``cell``'s ``arms`` table holds no done row."""
  table = read_table(cell / "arms", fmt)
  if table.empty or "decomposition" not in table.columns:
    return list(arms)
  label = table["decomposition"].astype(str)
  if "status" in table.columns:
    label = label[table["status"].astype(str) == "done"]
  held = set(label)
  return [arm for arm in arms if arm not in held]


def overlay_added(
  source: Path,
  added: Path,
  out: Path,
  fmt: str,
  *,
  arms: Sequence[str] = ARMS,
  files: Sequence[str] = FILES,
) -> Overlaid:
  """Overlay the arms added into ``added`` on ``source``'s cells, in ``out``.

  Parameters
  ----------
  source : pathlib.Path
      The study's output directory the arms were added to, read only.
  added : pathlib.Path
      The root they were added into, read only.
  out : pathlib.Path
      The root of the overlaid cells, outside both.
  fmt : str
      The cells' table format.
  arms : sequence of str, default=ARMS
      The labels of the arms whose rows are taken from ``added``.
  files : sequence of str, default=FILES
      The files of each cell taken from ``added``.

  Returns
  -------
  Overlaid
      The keys written, those already finished in ``out``, and those of
      ``added`` left out, with the reason.

  Raises
  ------
  ValueError
      If ``out`` lies inside ``source`` or ``added``, or ``added`` holds no
      cells folder.
  """
  resolved = out.resolve()
  for root in (source, added):
    inside = root.resolve()
    if resolved == inside or inside in resolved.parents:
      raise ValueError(f"out must lie outside {root}; got {out}")
  if not (added / "cells").is_dir():
    raise ValueError(f"added must hold a cells folder; got {added}")
  (out / "cells").mkdir(parents=True, exist_ok=True)
  replace_text(
    out / RECORD,
    json.dumps(
      {
        "source": str(source.resolve()),
        "added": str(added.resolve()),
        "arms": list(arms),
        "files": list(files),
      },
      indent=2,
    ),
  )
  written: list[str] = []
  kept: list[str] = []
  left_out: dict[str, str] = {}
  for cell in sorted((added / "cells").iterdir()):
    key = cell.name
    dest = out / "cells" / key
    if not (cell / "DONE").exists():
      reason = "refused" if (cell / "REFUSED").exists() else "not finished"
      left_out[key] = f"{reason} in {added}"
      continue
    if not (source / "cells" / key / "DONE").exists():
      left_out[key] = f"not finished in {source}"
      continue
    if (dest / "DONE").exists():
      kept.append(key)
      continue
    missing = [name for name in files if not (cell / name).is_file()]
    missing += _unfinished_arms(cell, fmt, arms)
    if missing:
      left_out[key] = f"{missing} absent in {added}"
      continue
    _overlay_cell(source / "cells" / key, cell, dest, fmt, arms, files)
    written.append(key)
  for key, reason in left_out.items():
    logger.warning("cell %s left out: %s", key, reason)
  return Overlaid(tuple(written), tuple(kept), left_out)


def runs_copied(root: Path) -> set[Path]:
  """The run folders the cells of ``root`` are copies of, resolved.

  Parameters
  ----------
  root : pathlib.Path
      An output directory.

  Returns
  -------
  set of pathlib.Path
      ``root`` itself and, where it is an overlay (:data:`RECORD`), the run
      it copied the stored arms from: what was written from that run's
      cells, such as their pseudo-observations, holds for its copies.
  """
  runs = {root.resolve()}
  record = root / RECORD
  if record.is_file():
    runs.add(Path(str(json.loads(record.read_text())["source"])).resolve())
  return runs


def main(argv: Sequence[str] | None = None) -> int:
  """Run the overlay from the command line.

  Parameters
  ----------
  argv : sequence of str, optional
      The arguments; ``sys.argv[1:]`` by default.

  Returns
  -------
  int
      The exit status: 0.
  """
  parser = argparse.ArgumentParser(
    prog="python -m npcc.experiments.study.overlay",
    description=(
      "Copy each cell finished in --in and in --added into --out, with the "
      "rows of the named arms and the named files of --added; read with "
      "npcc-summary --in RUN --in OUT --supersede RUN=OUT."
    ),
  )
  parser.add_argument("--in", dest="source", type=Path, required=True)
  parser.add_argument("--added", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument(
    "--arm",
    dest="arms",
    action="append",
    default=None,
    help=f"An arm label taken from --added; default {list(ARMS)}.",
  )
  parser.add_argument(
    "--file",
    dest="files",
    action="append",
    default=None,
    help=f"A cell file taken from --added; default {list(FILES)}.",
  )
  parser.add_argument("--format", choices=("csv", "parquet"), default="csv")
  args = parser.parse_args(argv)
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
  result = overlay_added(
    args.source,
    args.added,
    args.out,
    args.format,
    arms=tuple(args.arms or ARMS),
    files=tuple(args.files or FILES),
  )
  print(
    f"written {len(result.written)}, kept {len(result.kept)}, left out "
    f"{len(result.left_out)}"
  )
  return 0


if __name__ == "__main__":
  sys.exit(main())
