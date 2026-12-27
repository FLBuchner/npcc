r"""Draw the paper's data figures from the committed summary tables.

Each command reads one table that ``npcc-summary`` wrote and draws one PDF at
the paper's text width, so that the fonts keep their size there::

    python scripts/paper/figures.py kl --table S1/figure_s1a.csv --out kl.pdf
    python scripts/paper/figures.py members --table S4/figure_s4b.csv \
      --out members.pdf
    python scripts/paper/figures.py stations \
      --table A1/a1_added_after_l365_station_nll.csv --out stations.pdf

``kl`` is the divergence against ``n`` for one learner, one panel per process
and dimension; ``members`` the divergence against the number of orders or
structures averaged, one panel per process and learner; ``stations`` the log
score that each weather station gains over recalibrated independence, the
chain rule's against the constant vine's and the one-direction vine's.

An estimator has one color, line and marker in every figure, those of the
figure of Kendall's tau (``tau_figure/plot.py``), so that a panel without one
of them does not repaint the others.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

if TYPE_CHECKING:
  from matplotlib.axes import Axes
  from matplotlib.figure import Figure

#: The paper's text width in inches (12 pt article, JCGS geometry).
WIDTH = 6.4

#: Each estimator's color, label, line and marker.
STYLE: dict[str, dict[str, object]] = {
  "chain": {
    "color": "#257de0",
    "label": "chain rule",
    "linestyle": "-",
    "marker": "o",
  },
  "onedir": {
    "color": "#f47230",
    "label": "one-direction vine",
    "linestyle": "-",
    "marker": "s",
  },
  "averaged": {
    "color": "#f47230",
    "label": "RCBicop vine",
    "linestyle": "--",
    "marker": "s",
  },
  "constant-vine": {
    "color": "#00b894",
    "label": "constant vine",
    "linestyle": "--",
    "marker": "^",
  },
  "constant-gaussian": {
    "color": "#6a4ce2",
    "label": "constant Gaussian",
    "linestyle": ":",
    "marker": "v",
  },
  "independence": {
    "color": "#767676",
    "label": "independence",
    "linestyle": "-.",
    "marker": "",
  },
}

#: The processes of the i.i.d. simulations, as the tables and the paper name
#: them.
PROCESSES: dict[str, str] = {
  "mixture": "Mixture",
  "vine": "Simplified vine",
  "nsvine": "Non-simplified vine",
}

#: The tabular learners, as the tables and the paper name them.
LEARNERS: dict[str, str] = {
  "tabpfn-quantiles": "TabPFN-3",
  "tabicl": "TabICLv2",
  "nori": "Nori",
}


def estimator(arm: str) -> str | None:
  """The key of :data:`STYLE` that the label ``arm`` of a table names.

  A one-direction vine carries its training, ``vine-folds10-onedir``; a refit
  of the averaged vine (``-refit``) is a check and is not drawn.
  """
  if arm in STYLE:
    return arm
  if arm == "vine":
    return "averaged"
  if arm.startswith("vine") and arm.endswith("-onedir") and "refit" not in arm:
    return "onedir"
  return None


def tidy(ax: Axes) -> None:
  """Recessive grid and axes, and small tick labels."""
  ax.tick_params(labelsize=7, length=2.5)
  ax.grid(color="#e5e5e5", linewidth=0.5)
  ax.set_axisbelow(True)
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)


def legend(fig: Figure, axes: list[Axes], ncol: int) -> None:
  """One legend below the panels, in the order of :data:`STYLE`."""
  found = {}
  for ax in axes:
    for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
      found.setdefault(label, handle)
  order = [str(s["label"]) for s in STYLE.values() if s["label"] in found]
  fig.legend(
    [found[label] for label in order],
    order,
    loc="lower center",
    ncol=ncol,
    fontsize=7.5,
    frameon=False,
    handlelength=2.4,
    columnspacing=1.4,
    handletextpad=0.5,
  )


def line(
  ax: Axes, rows: pd.DataFrame, x: str, name: str, *, size: float = 3.5
) -> None:
  """One estimator's means against ``x``, with bars of two standard errors."""
  rows = rows.sort_values(x)
  style = STYLE[name]
  ax.errorbar(
    rows[x],
    rows["mean"],
    yerr=2.0 * rows["se"].fillna(0.0),
    linewidth=1.4,
    elinewidth=0.9,
    capsize=0,
    markersize=size,
    markeredgecolor="white",
    markeredgewidth=0.5,
    zorder=2 if name == "independence" else 3,
    **style,
  )


def draw_kl(
  table: pd.DataFrame,
  *,
  learner: str,
  metric: str,
  log: bool,
  dims: list[int] | None = None,
) -> Figure:
  """The divergence against ``n``: processes in rows, dimensions in columns.

  Only the dimensions of ``dims`` are read, all of the table's if it is None.
  """
  rows = table[(table["metric"] == metric) & (table["backend"] == learner)]
  if dims is not None:
    rows = rows[rows["d"].isin(dims)]
  rows = rows.assign(name=rows["arm"].map(estimator)).dropna(subset=["name"])
  rows = rows[rows["name"] != "averaged"]
  columns = sorted(rows["d"].unique())
  names = [p for p in PROCESSES if p in set(rows["dgp"])]
  if not names:
    raise SystemExit(f"no row of {learner} and {metric} in the table")
  fig, axes = plt.subplots(
    len(names),
    len(columns),
    figsize=(WIDTH, 1.65 * len(names) + 0.55),
    squeeze=False,
    sharex=True,
  )
  for i, process in enumerate(names):
    for j, d in enumerate(columns):
      ax = axes[i][j]
      panel = rows[(rows["dgp"] == process) & (rows["d"] == d)]
      for name in reversed(list(STYLE)):
        part = panel[panel["name"] == name]
        if not part.empty:
          if part["n"].duplicated().any():
            raise SystemExit(f"two rows of {name} for one n at d = {d}")
          line(ax, part, "n", name)
      ax.set_xscale("log")
      ax.set_xticks([500, 1000, 2000], ["500", "1000", "2000"])
      ax.minorticks_off()
      ax.set_xlim(430, 2350)
      if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
      else:
        ax.set_ylim(bottom=0.0)
      tidy(ax)
      if i == 0:
        ax.set_title(f"$d = {d}$", fontsize=9)
      if j == 0:
        ax.set_ylabel(f"{PROCESSES[process]}\ndivergence", fontsize=8)
      if i == len(names) - 1:
        ax.set_xlabel("$n$", fontsize=8)
  flat = [ax for line_ in axes for ax in line_]
  legend(fig, flat, ncol=5)
  fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0), w_pad=0.8, h_pad=0.8)
  return fig


def draw_members(table: pd.DataFrame, *, d: int, n: int) -> Figure:
  """The divergence against the number of members: learners in rows."""
  rows = table[
    (table["metric"] == "kl") & (table["d"] == d) & (table["n"] == n)
  ]
  rows = rows.assign(name=rows["arm"].map(estimator)).dropna(subset=["name"])
  learners = [b for b in LEARNERS if b in set(rows["backend"])]
  names = [p for p in PROCESSES if p in set(rows["dgp"])]
  if not learners or not names:
    raise SystemExit(f"no row at d = {d} and n = {n} in the table")
  fig, axes = plt.subplots(
    len(learners),
    len(names),
    figsize=(WIDTH, 1.55 * len(learners) + 0.55),
    squeeze=False,
    sharey="col",
  )
  for i, learner in enumerate(learners):
    for j, process in enumerate(names):
      ax = axes[i][j]
      panel = rows[(rows["backend"] == learner) & (rows["dgp"] == process)]
      for name in ("averaged", "onedir", "chain"):
        part = panel[panel["name"] == name]
        if not part.empty:
          line(ax, part, "k", name)
      top = int(panel["k"].max()) if not panel.empty else 5
      ax.set_xticks(range(1, top + 1))
      ax.set_xlim(0.6, top + 0.4)
      tidy(ax)
      if i == 0:
        ax.set_title(PROCESSES[process], fontsize=9)
      if j == 0:
        ax.set_ylabel(f"{LEARNERS[learner]}\ndivergence", fontsize=8)
      if i == len(learners) - 1:
        ax.set_xlabel("$K$", fontsize=8)
  legend(fig, [ax for line_ in axes for ax in line_], ncol=3)
  fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0), w_pad=0.8, h_pad=0.8)
  return fig


def draw_stations(table: pd.DataFrame, *, context_length: int) -> Figure:
  """Each station's gain over recalibrated independence, two by two.

  The chain rule's gain is on the vertical axis of both panels, the constant
  vine's and the one-direction vine's on the horizontal ones; a station above
  the diagonal gains more with the chain rule.
  """
  rows = table[
    (table["score"] == "joint_nll")
    & (table["context_length"] == context_length)
  ]
  wide = rows.pivot(index="station", columns="arm", values="value")
  gain = wide.rsub(wide["recal"], axis=0)
  others = {
    "constant-vine": "constant vine",
    "vine-mixture": "one-direction vine",
  }
  used = gain[["chain-mixture", *others]]
  if used.isna().any(axis=None):
    raise SystemExit("every station needs a score of every estimator drawn")
  low, high = float(used.min().min()), float(used.max().max())
  pad = 0.04 * (high - low)
  limits = (min(low - pad, 0.0), high + pad)
  fig, axes = plt.subplots(
    1, 2, figsize=(WIDTH, 3.25), sharex=True, sharey=True
  )
  for ax, (arm, label), letter in zip(axes, others.items(), "ab", strict=True):
    ax.plot(limits, limits, color="#767676", linewidth=0.8, zorder=1)
    ax.scatter(
      gain[arm],
      gain["chain-mixture"],
      s=20,
      color=str(STYLE["chain"]["color"]),
      edgecolor="white",
      linewidth=0.6,
      zorder=3,
    )
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal")
    ax.set_xlabel(f"gain of the {label}", fontsize=8)
    ax.set_title(f"({letter})", fontsize=9)
    tidy(ax)
  axes[0].set_ylabel("gain of the chain rule", fontsize=8)
  fig.tight_layout(w_pad=1.5)
  return fig


def main(argv: list[str] | None = None) -> int:
  """Read one table and write one figure."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  commands = parser.add_subparsers(dest="command", required=True)
  kl = commands.add_parser("kl", help="divergence against n")
  kl.add_argument(
    "--learner", choices=list(LEARNERS), default="tabpfn-quantiles"
  )
  kl.add_argument("--metric", choices=["kl", "copula_kl"], default="kl")
  kl.add_argument("--log", action="store_true", help="logarithmic divergence")
  kl.add_argument(
    "--dims",
    type=int,
    nargs="+",
    default=None,
    help="the dimensions to draw, such as 5 10 (default: all of the table's)",
  )
  members = commands.add_parser("members", help="divergence against K")
  members.add_argument("--d", type=int, default=10)
  members.add_argument("--n", type=int, default=1000)
  stations = commands.add_parser("stations", help="gain per station")
  stations.add_argument("--context-length", type=int, default=730)
  for command in (kl, members, stations):
    command.add_argument("--table", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
  args = parser.parse_args(argv)
  table = pd.read_csv(args.table)
  if args.command == "kl":
    fig = draw_kl(
      table,
      learner=args.learner,
      metric=args.metric,
      log=args.log,
      dims=args.dims,
    )
  elif args.command == "members":
    fig = draw_members(table, d=args.d, n=args.n)
  else:
    fig = draw_stations(table, context_length=args.context_length)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  # A fixed creation date, so that the same table gives the same file.
  fig.savefig(args.out, metadata={"CreationDate": None})
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
