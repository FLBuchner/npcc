"""``scripts/paper/s5_repeat.py``: S5's repeat of three cells, beside the first.

The script is not a package module, so it is loaded with :mod:`runpy`.
"""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pandas as pd
import pytest

if TYPE_CHECKING:
  from collections.abc import Callable

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/paper/s5_repeat.py"
KEY = "iid__vine-b30df83c.1c8f0e21__d5__n1000__nori__pf5__r0"
CARD = "NVIDIA GeForce RTX 3090"


def _main() -> Callable[[list[str]], int]:
  main = runpy.run_path(str(SCRIPT))["main"]
  return cast("Callable[[list[str]], int]", main)


def _cell(out: Path, scale: float) -> None:
  """A finished cell under ``out`` whose steps take ``scale`` times 1 s."""
  rows = [
    ("margin_fit", None),
    ("copula_data", None),
    ("margin_eval", None),
    ("structure", "chain"),
    ("copula_fit", "chain"),
    ("copula_eval", "chain"),
    ("copula_eval_true", "chain"),
  ]
  timing = pd.DataFrame(
    {
      "cell": KEY,
      "backend": "nori",
      "d": 5,
      "n": 1000,
      "step": [step for step, _ in rows],
      "decomposition": [arm for _, arm in rows],
      "seconds": scale,
      "device_name": CARD,
    }
  )
  cell = out / "cells" / KEY
  cell.mkdir(parents=True)
  timing.to_csv(cell / "timing.csv", index=False)
  (cell / "DONE").touch()


def _nodes(path: Path, repeat_node: str) -> Path:
  path.write_text(
    "position\tkey\tfirst_job\tfirst_node\trepeat_job\trepeat_node\n"
    f"5\t{KEY}\t15427781_5\tgpu017\t15431705_5\t{repeat_node}\n"
  )
  return path


def _runs(tmp_path: Path) -> tuple[Path, Path]:
  first, repeat = tmp_path / "first", tmp_path / "repeat"
  _cell(first, 1.0)
  _cell(repeat, 1.5)
  return first, repeat


def test_the_nodes_of_both_runs_reach_the_table(tmp_path: Path) -> None:
  """Each row must carry both runs' nodes and the relative difference.

  Without them, the table could not show that the repeat ran on another
  node than the first run, which is the point of the repeat.
  """
  first, repeat = _runs(tmp_path)
  nodes = _nodes(tmp_path / "nodes.tsv", "gpu021")
  out = tmp_path / "out"
  argv = ["--first", str(first), "--repeat", str(repeat)]
  argv += ["--nodes", str(nodes), "--out", str(out)]
  assert _main()(argv) == 0
  table = pd.read_csv(out / "repeat.csv")
  assert set(table["first_node"]) == {"gpu017"}
  assert set(table["repeat_node"]) == {"gpu021"}
  assert table["rel_diff"].to_numpy() == pytest.approx(0.5)
  chain = table.set_index(["arm", "phase"])["seconds_first"]
  assert chain["chain", "fit"] == pytest.approx(2.0)
  assert chain["chain", "eval"] == pytest.approx(1.0)
  assert chain["margins", "eval"] == pytest.approx(2.0)


def test_a_pending_repeat_node_is_refused(tmp_path: Path) -> None:
  """A ``repeat_node`` still reading ``pending`` must stop the script.

  ``s5-submit.sh repeat`` writes ``pending`` until ``repeat-status`` runs;
  copied into ``repeat.csv``, it would read as if it named a node.
  """
  first, repeat = _runs(tmp_path)
  nodes = _nodes(tmp_path / "nodes.tsv", "pending")
  out = tmp_path / "out"
  argv = ["--first", str(first), "--repeat", str(repeat)]
  argv += ["--nodes", str(nodes), "--out", str(out)]
  with pytest.raises(SystemExit, match="repeat_node must name a node"):
    _main()(argv)
  assert not (out / "repeat.csv").exists()


def test_a_cell_without_a_nodes_row_is_refused(tmp_path: Path) -> None:
  """A compared cell missing from ``--nodes`` must stop the script.

  A left merge would otherwise leave its nodes blank in ``repeat.csv``.
  """
  first, repeat = _runs(tmp_path)
  nodes = tmp_path / "nodes.tsv"
  nodes.write_text(
    "position\tkey\tfirst_job\tfirst_node\trepeat_job\trepeat_node\n"
  )
  argv = ["--first", str(first), "--repeat", str(repeat)]
  argv += ["--nodes", str(nodes), "--out", str(tmp_path / "out")]
  with pytest.raises(SystemExit, match="must have a row for every"):
    _main()(argv)


def test_an_existing_repeat_table_is_not_replaced(tmp_path: Path) -> None:
  """A second run into the same ``--out`` must not overwrite ``repeat.csv``.

  A cited summary folder is written once; replacing its table without a word
  would lose the cited numbers.
  """
  first, repeat = _runs(tmp_path)
  out = tmp_path / "out"
  out.mkdir()
  (out / "repeat.csv").write_text("kept\n")
  argv = ["--first", str(first), "--repeat", str(repeat), "--out", str(out)]
  with pytest.raises(SystemExit, match="must not hold a repeat.csv"):
    _main()(argv)
  assert (out / "repeat.csv").read_text() == "kept\n"
