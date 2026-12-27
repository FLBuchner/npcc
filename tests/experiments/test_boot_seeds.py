"""``scripts/paper/boot_seeds.py``, on summaries whose readings are known."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import pytest

if TYPE_CHECKING:
  from collections.abc import Sequence

SCRIPT = Path(__file__).parents[2] / "scripts/paper/boot_seeds.py"


def _summary(
  folder: Path, lows: Sequence[float], *, mean: float = 0.2, se: float = 0.1
) -> Path:
  """A summary with a table of three comparisons, in a subfolder.

  The last comparison has no interval, but a value that a seed moves.
  """
  (folder / "a1").mkdir(parents=True)
  pd.DataFrame(
    {
      "context_length": 730,
      "primary": ["chain", "vine", "simulated"],
      "observed": [mean, 0.3, se],
      "low": [*lows, None],
      "high": [0.5, 0.6, None],
      "se": se,
      "note": "",
      "source": str(folder),
    }
  ).to_csv(folder / "a1" / "paired.csv", index=False)
  pd.DataFrame({"value": [mean]}).to_csv(folder / "levels.csv", index=False)
  return folder


def _run(out: Path, *summaries: str, options: tuple[str, ...] = ()) -> object:
  main = runpy.run_path(str(SCRIPT))["main"]
  return main(["--out", str(out), *options, "--summary", *summaries])


def test_a_reading_that_one_seed_changes_is_listed(tmp_path: Path) -> None:
  """A comparison must be listed as soon as one summary reads it differently.

  The paper calls the listed comparisons not clear. One that only the last
  seed changes, or one in a subfolder, would otherwise be stated as clear. The
  folder in ``source``, another for each summary, must not get in the way.
  """
  folders = [
    _summary(tmp_path / label, lows)
    for label, lows in (
      ("first", [0.01, 0.1]),
      ("second", [0.02, 0.2]),
      ("third", [-0.01, 0.1]),
    )
  ]
  out = tmp_path / "boot_seeds.csv"
  names = [f"{s}={f}" for s, f in zip(("2026", "1", "2"), folders, strict=True)]
  assert _run(out, *names) == 0
  table = pd.read_csv(out)
  assert table["table"].tolist() == ["a1/paired.csv"]
  assert table["comparison"].tolist() == ["context_length=730; primary=chain"]
  row = table.iloc[0]
  assert row["estimate"] == pytest.approx(0.2)
  assert row[["low_2026", "low_1", "low_2"]].tolist() == pytest.approx(
    [0.01, 0.02, -0.01]
  )
  assert _run(out, *names[:2]) == 0
  same = pd.read_csv(out)
  assert same.empty
  assert list(same.columns)[-2:] == ["low_1", "high_1"]


def test_a_change_outside_the_intervals_is_refused(tmp_path: Path) -> None:
  """An estimate that moves between the summaries must stop the script.

  The seeds are compared to judge the bootstrap; another estimate means that
  the summaries come from other scores or other code.
  """
  first = _summary(tmp_path / "first", [0.01, 0.1])
  moved = _summary(tmp_path / "moved", [0.01, 0.1], mean=0.21)
  with pytest.raises(ValueError, match="must not change outside its intervals"):
    _run(tmp_path / "out.csv", f"2026={first}", f"1={moved}")


def test_simulated_rows_are_compared_only_when_asked(tmp_path: Path) -> None:
  """A row without an interval may move with the seed, but not otherwise.

  The checks of the comparison of tau hold simulations, which the seed moves.
  Between two numbers of replicates with one seed they must not move, and
  ``--every-row`` is what sees it.
  """
  first = _summary(tmp_path / "first", [0.01, 0.1])
  other = _summary(tmp_path / "other", [0.01, 0.1], se=0.4)
  out = tmp_path / "out.csv"
  assert _run(out, f"2026={first}", f"1={other}") == 0
  with pytest.raises(ValueError, match="must not change outside its intervals"):
    _run(out, f"2026={first}", f"1={other}", options=("--every-row",))
