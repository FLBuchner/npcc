"""Draw the figure of Kendall's tau against Z from its three panel tables.

    python scripts/paper/tau_figure/plot.py --a A/panel_a.csv \
      --b B/panel_b.csv --c C/panel_c.csv --out tau_against_z.pdf

Each table is one panel of ``python -m npcc.experiments.tau_figure``; a
panel left out leaves its axes out. The truth (in panel c, the observed
fitted PITs) is drawn in black, in panel (b) beside the truth given the
covariates alone, dashed; the chain and the vine as lines in the first two
categorical colors, and each constant copula, which has one tau, as a
dashed or dotted horizontal line across the panel.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

#: Each estimator's color, label, line and marker: fixed, so a panel without
#: one estimator does not repaint the others, and those of
#: ``scripts/paper/figures.py``. The vine's two densities share one style,
#: since only one of them appears in a main figure: ``vine`` and
#: ``vine-onedir`` are the one-direction vine, ``vine-orders`` the vine
#: averaged over its orders.
STYLE: dict[str, dict[str, object]] = {
  "truth": {"color": "#191919", "label": "truth", "linestyle": "-"},
  "truth-covariates": {
    "color": "#191919",
    "label": "truth given the covariates",
    "linestyle": "--",
  },
  "pits": {
    "color": "#191919",
    "label": "observed PITs",
    "linestyle": "-",
    "marker": "s",
  },
  "chain": {
    "color": "#257de0",
    "label": "chain rule",
    "linestyle": "-",
    "marker": "o",
  },
  "vine": {
    "color": "#f47230",
    "label": "one-direction vine",
    "linestyle": "-",
    "marker": "s",
  },
  "vine-onedir": {
    "color": "#f47230",
    "label": "one-direction vine",
    "linestyle": "-",
    "marker": "s",
  },
  "vine-orders": {
    "color": "#f47230",
    "label": "RCBicop vine",
    "linestyle": "-",
    "marker": "s",
  },
  "constant-vine": {
    "color": "#00b894",
    "label": "constant vine",
    "linestyle": "--",
  },
  "constant-gaussian": {
    "color": "#6a4ce2",
    "label": "constant Gaussian",
    "linestyle": ":",
  },
}

#: Each panel's point column, axis label and title.
PANELS: dict[str, tuple[str, str, str]] = {
  "a": ("z", "s = (x2 + x3) / 2", "(a) S1, vine process"),
  "b": ("day", "test day", "(b) S3, series 3"),
  "c": ("month", "month", "(c) A1, temperature, humidity"),
}


#: Panel (c)'s month ticks.
MONTHS = ("J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D")


def draw(ax: plt.Axes, frame: pd.DataFrame, panel: str) -> None:
  """Draw one panel's estimators on ``ax``."""
  column, xlabel, title = PANELS[panel]
  span = frame[column].dropna()
  lo, hi = float(span.min()), float(span.max())
  for name, style in STYLE.items():
    rows = frame[frame["estimator"] == name]
    if rows.empty:
      continue
    if rows[column].isna().all():
      ax.hlines(float(rows["tau"].iloc[0]), lo, hi, linewidth=1.5, **style)
      continue
    rows = rows.sort_values(column)
    # Panel (a) draws every point of its grid, too close for markers.
    line = {**style, "marker": None} if panel == "a" else style
    truth = name in ("truth", "truth-covariates")
    width = 1.0 if truth and panel == "b" else 2.0
    # The truth, against which the others are read, is drawn on top.
    on_top = 3 if truth or name == "pits" else 2
    ax.plot(
      rows[column],
      rows["tau"],
      linewidth=width,
      markersize=3,
      zorder=on_top,
      **line,
    )
  if panel == "c":
    ax.set_title(title, fontsize=9)
    ax.set_xticks(range(1, 13), MONTHS)
  else:
    pair = str(frame["pair"].dropna().iloc[0])
    ax.set_title(f"{title}, {pair}", fontsize=9)
  ax.set_xlabel(xlabel, fontsize=8)
  ax.tick_params(labelsize=7)
  ax.grid(color="#e5e5e5", linewidth=0.5)
  ax.set_axisbelow(True)
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)


def main() -> None:
  """Read the panel tables and write the figure."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  for panel in PANELS:
    parser.add_argument(f"--{panel}", type=Path, default=None)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  tables = {
    p: pd.read_csv(getattr(args, p))
    for p in PANELS
    if getattr(args, p) is not None
  }
  if not tables:
    parser.error("give at least one panel table")
  fig, axes = plt.subplots(
    1, len(tables), figsize=(2.6 * len(tables), 2.6), squeeze=False
  )
  for ax, (panel, frame) in zip(axes[0], tables.items(), strict=True):
    draw(ax, frame, panel)
  axes[0][0].set_ylabel("Kendall's tau", fontsize=8)
  handles, labels = [], []
  for ax in axes[0]:
    for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
      if label not in labels:
        handles.append(handle)
        labels.append(label)
  # About two legend entries fit beside each other under one panel; the
  # legend wraps onto more rows, and the figure grows to hold them.
  ncol = min(len(labels), 2 * len(tables))
  rows = -(-len(labels) // ncol)
  legend_height = 0.2 + 0.15 * rows
  fig.set_figheight(2.6 + legend_height)
  fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=ncol,
    fontsize=7,
    frameon=False,
  )
  fig.tight_layout(rect=(0.0, legend_height / (2.6 + legend_height), 1, 1))
  fig.savefig(args.out, bbox_inches="tight")


if __name__ == "__main__":
  main()
