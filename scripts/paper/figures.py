r"""Draw the paper's data figures from the committed summary tables.

Each command reads one table that ``npcc-summary`` wrote and draws one PDF at
the paper's text width, so that the fonts keep their size there::

    python scripts/paper/figures.py kl --table S1/figure_s1a.csv --out kl.pdf
    python scripts/paper/figures.py members --table S4/figure_s4b.csv \
      --out members.pdf
    python scripts/paper/figures.py stations \
      --table A1/a1_station_scores.csv --out stations.pdf
    python scripts/paper/figures.py reliability --table TAU/fifths.csv \
      --out reliability.pdf
    python scripts/paper/figures.py months --table A1/tau/L730/panel_c.csv \
      --out months.pdf
    python scripts/paper/figures.py dependence --table S3/tau/panel_a.csv \
      --out dependence.pdf

``kl`` is the divergence against ``n`` for one learner, one panel per process
and dimension; ``members`` the divergence against the number of orders or
structures averaged, one panel per process and learner; ``stations`` the log
score that each weather station gains over independence on corrected margins,
the chain rule's against the constant vine's and the vine's. On the table of
the first version of the forecasting estimator, the reference is recalibrated
independence, which is the same without the change of the margins.
``reliability`` is the observed Kendall's tau of temperature and humidity
against the predicted one, by fifths of the days of a station, from the tables
of ``tau_reliability.py``, and ``months`` the monthly means of both.
``dependence`` is Kendall's tau of one pair of variables against the
covariates in the simulations, where the truth is known: along a path of
covariate values in an i.i.d. sample (``panel_a.csv``), and over the test year
of a series (``panel_b.csv``, read from the same folder).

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
from paper_labels import ESTIMATORS, LEARNERS, PROCESSES

if TYPE_CHECKING:
  from matplotlib.axes import Axes
  from matplotlib.figure import Figure

#: The paper's text width in inches (12 pt article, JCGS geometry).
WIDTH = 6.4

#: Each estimator's color, label, line and marker.
STYLE: dict[str, dict[str, object]] = {
  "chain": {
    "color": "#257de0",
    "label": ESTIMATORS["chain"],
    "linestyle": "-",
    "marker": "o",
  },
  "orders": {
    "color": "#f47230",
    "label": ESTIMATORS["orders"],
    "linestyle": "-",
    "marker": "s",
  },
  "onedir": {
    "color": "#f47230",
    "label": ESTIMATORS["onedir"],
    "linestyle": "-",
    "marker": "s",
  },
  "averaged": {
    "color": "#f47230",
    "label": ESTIMATORS["averaged"],
    "linestyle": "--",
    "marker": "s",
  },
  "constant-vine": {
    "color": "#00b894",
    "label": ESTIMATORS["constant-vine"],
    "linestyle": "--",
    "marker": "^",
  },
  "constant-gaussian": {
    "color": "#6a4ce2",
    "label": ESTIMATORS["constant-gaussian"],
    "linestyle": ":",
    "marker": "v",
  },
  "independence": {
    "color": "#767676",
    "label": ESTIMATORS["independence"],
    "linestyle": "-.",
    "marker": "",
  },
}


#: The truth in the figure of Kendall's tau in the simulations.
TRUTHS: dict[str, dict[str, object]] = {
  "truth": {"linestyle": "-", "label": "truth"},
  "truth-covariates": {
    "linestyle": (0, (3, 1.5)),
    "label": "truth given the covariates",
  },
}

#: The application's pair with the strongest dependence, as its tables name it.
TEMPERATURE_HUMIDITY = "obs:air_temperature-obs:relative_humidity"

#: The two densities of a fitted vine that the paper can show, by the end of
#: their labels.
VINES: tuple[str, ...] = ("orders", "onedir")


def estimator(arm: str) -> str | None:
  """The key of :data:`STYLE` that the label ``arm`` of a table names.

  A vine carries its training, ``vine-folds10-onedir`` for one direction and
  ``vine-folds10-orders`` for the average over its orders; a refit of the
  averaged vine (``-refit``) is a check and is not drawn.
  """
  if arm in STYLE:
    return arm
  if arm == "vine":
    return "averaged"
  if arm.startswith("vine") and "refit" not in arm:
    for name in VINES:
      if arm.endswith(f"-{name}"):
        return name
  return None


def one_vine(names: set[str], vine: str | None) -> set[str]:
  """``names`` with the vine ``vine`` alone, or as they are if only one is there.

  A table can hold two densities of the same fitted vines, and the figures of
  the paper show one of them.
  """
  held = names & set(VINES)
  if vine is None:
    if len(held) > 1:
      raise SystemExit(f"name one of the vines {sorted(held)} with --vine")
    return names
  if vine not in held:
    raise SystemExit(f"no {vine} vine in the table, which has {sorted(held)}")
  return names - (set(VINES) - {vine})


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
  vine: str | None = None,
) -> Figure:
  """The divergence against ``n``: processes in rows, dimensions in columns.

  Only the dimensions of ``dims`` are read, all of the table's if it is None.
  ``vine`` names the vine to draw where the table has two (:func:`one_vine`).
  """
  rows = table[(table["metric"] == metric) & (table["backend"] == learner)]
  if dims is not None:
    rows = rows[rows["d"].isin(dims)]
  rows = rows.assign(name=rows["arm"].map(estimator)).dropna(subset=["name"])
  rows = rows[rows["name"] != "averaged"]
  rows = rows[rows["name"].isin(one_vine(set(rows["name"]), vine))]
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
        score = "copula" if metric == "copula_kl" else "joint"
        ax.set_ylabel(f"{PROCESSES[process]}\n{score} divergence", fontsize=8)
      if i == len(names) - 1:
        ax.set_xlabel("$n$", fontsize=8)
  flat = [ax for line_ in axes for ax in line_]
  legend(fig, flat, ncol=5)
  fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0), w_pad=0.8, h_pad=0.8)
  return fig


def draw_members(
  table: pd.DataFrame, *, d: int, n: int, vine: str | None = None
) -> Figure:
  """The divergence against the number of members: learners in rows.

  A table with several densities of the vines needs ``vine``, and the averaged
  one is drawn only from a table that has no other.
  """
  rows = table[
    (table["metric"] == "kl") & (table["d"] == d) & (table["n"] == n)
  ]
  rows = rows.assign(name=rows["arm"].map(estimator)).dropna(subset=["name"])
  shown = one_vine(set(rows["name"]), vine)
  if shown & set(VINES):
    shown.discard("averaged")
  rows = rows[rows["name"].isin(shown)]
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
      for name in ("averaged", *VINES, "chain"):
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


def draw_stations(
  table: pd.DataFrame, *, context_length: int, vine: str = "orders"
) -> Figure:
  """Each station's gain over independence on corrected margins, two by two.

  The chain rule's gain is on the vertical axis of both panels, the constant
  vine's and the vine's on the horizontal ones; a station above the diagonal
  gains more with the chain rule. The table of the first version of the
  forecasting estimator calls its mixtures ``chain-mixture`` and
  ``vine-mixture``, a one-direction vine, and its reference is ``recal``.
  """
  rows = table[
    (table["score"] == "joint_nll")
    & (table["context_length"] == context_length)
  ]
  wide = rows.pivot(index="station", columns="arm", values="value")
  if "chain-mixture" in wide:
    chain, reference = "chain-mixture", "recal"
    others = {
      "constant-vine": ESTIMATORS["constant-vine"],
      "vine-mixture": ESTIMATORS["onedir"],
    }
  else:
    chain, reference = "chain", "independence"
    others = {
      "constant-vine": ESTIMATORS["constant-vine"],
      f"vine-{vine}": ESTIMATORS[vine],
    }
  missing = [arm for arm in (chain, reference, *others) if arm not in wide]
  if missing:
    raise SystemExit(f"no log score of {missing} at L = {context_length}")
  gain = wide.rsub(wide[reference], axis=0)
  used = gain[[chain, *others]]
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
      gain[chain],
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


def draw_reliability(
  fifths: pd.DataFrame,
  spread: pd.DataFrame,
  *,
  context_length: int,
  pair: str = TEMPERATURE_HUMIDITY,
  vine: str = "orders",
) -> Figure:
  """Observed against predicted Kendall's tau, a panel per decomposition.

  Each point is a fifth of the days of every station, with the 95% interval
  of the observed tau. The solid line is the diagonal, and the dashed one the
  constant vine's tau, at which every point would lie if the dependence were
  the same on all days.
  """
  arms = {"chain": "chain", f"vine-{vine}": vine}

  def at(table: pd.DataFrame, arm: str) -> pd.DataFrame:
    rows = table[
      (table["context_length"] == context_length)
      & (table["pair"] == pair)
      & (table["estimator"] == arm)
    ]
    if rows.empty:
      raise SystemExit(f"no {arm} for {pair} at L = {context_length}")
    return rows

  constant = float(at(spread, "constant-vine")["tau"].iloc[0])
  points = {arm: at(fifths, arm).sort_values("group") for arm in arms}
  every = pd.concat(points.values())
  low = float(every[["predicted", "low"]].min().min())
  high = float(every[["predicted", "high"]].max().max())
  limits = (low - 0.03 * (high - low), high + 0.03 * (high - low))
  fig, axes = plt.subplots(
    1, 2, figsize=(WIDTH, 3.25), sharex=True, sharey=True
  )
  for ax, (arm, name), letter in zip(axes, arms.items(), "ab", strict=True):
    rows, style = points[arm], STYLE[name]
    ax.plot(limits, limits, color="#767676", linewidth=0.8, zorder=1)
    ax.axhline(
      constant,
      color=str(STYLE["constant-vine"]["color"]),
      linestyle="--",
      linewidth=1.2,
      zorder=2,
    )
    ax.annotate(
      ESTIMATORS["constant-vine"],
      (limits[0], constant),
      xytext=(4, 2),
      textcoords="offset points",
      ha="left",
      va="bottom",
      fontsize=7.5,
      color="#404040",
    )
    ax.errorbar(
      rows["predicted"],
      rows["observed"],
      yerr=[
        rows["observed"] - rows["low"],
        rows["high"] - rows["observed"],
      ],
      color=str(style["color"]),
      marker=str(style["marker"]),
      linestyle="none",
      elinewidth=1.1,
      capsize=0,
      markersize=5,
      markeredgecolor="white",
      markeredgewidth=0.6,
      zorder=3,
    )
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal")
    ax.set_xlabel("predicted tau", fontsize=8)
    ax.set_title(f"({letter}) {style['label']}", fontsize=9)
    tidy(ax)
  axes[0].set_ylabel("observed tau", fontsize=8)
  fig.tight_layout(w_pad=1.5)
  return fig


def draw_months(table: pd.DataFrame, *, vine: str = "orders") -> Figure:
  """Kendall's tau of temperature and humidity, by month of the test year.

  The predicted taus are means over the days of a month and the stations, the
  observed one the tau of the PITs within a station and month, averaged over
  the stations. A constant copula has one tau, drawn as a line across.
  """
  fig, ax = plt.subplots(figsize=(0.62 * WIDTH, 2.6))
  names = {
    "constant-vine": "constant-vine",
    "constant-gaussian": "constant-gaussian",
    "chain": "chain",
    f"vine-{vine}": vine,
  }
  for arm, name in names.items():
    rows = table[table["estimator"] == arm].sort_values("month")
    if rows.empty:
      raise SystemExit(f"no {arm} in the table")
    style = STYLE[name]
    if name.startswith("constant"):
      ax.axhline(
        float(rows["tau"].iloc[0]),
        color=str(style["color"]),
        linestyle=str(style["linestyle"]),
        linewidth=1.2,
        label=str(style["label"]),
        zorder=2,
      )
    else:
      ax.plot(
        rows["month"],
        rows["tau"],
        linewidth=1.4,
        markersize=3.5,
        markeredgecolor="white",
        markeredgewidth=0.5,
        zorder=3,
        **style,
      )
  seen = table[table["estimator"] == "pits"].sort_values("month")
  ax.plot(
    seen["month"],
    seen["tau"],
    color="#191919",
    linewidth=0.9,
    marker="D",
    markersize=3.5,
    label="observed",
    zorder=4,
  )
  ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
  ax.set_xlabel("month", fontsize=8)
  ax.set_ylabel("Kendall's tau", fontsize=8)
  tidy(ax)
  ax.legend(
    loc="center left",
    bbox_to_anchor=(1.01, 0.5),
    fontsize=7.5,
    frameon=False,
    handlelength=2.4,
  )
  fig.tight_layout()
  return fig


def draw_dependence(
  sample: pd.DataFrame, series: pd.DataFrame, *, vine: str = "orders"
) -> Figure:
  """Kendall's tau of one pair against the covariates, truth and estimators.

  On the left an i.i.d. sample, along a path of covariate values; on the right
  the test year of a series, whose truth given the past also moves with the
  hidden regime. A constant copula has one tau, drawn as a line across.
  """
  fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75))
  names = {"chain": "chain", f"vine-{vine}": vine}
  constant = ("constant-vine", "constant-gaussian")
  panels = (
    (sample, "z", r"covariate index $s$", "(a) i.i.d. sample"),
    (series, "day", "day of the test year", "(b) series"),
  )
  for ax, (table, x, label, title) in zip(axes, panels, strict=True):
    for arm in (*constant, *names):
      rows = table[table["estimator"] == arm].sort_values(x)
      if rows.empty:
        raise SystemExit(f"no {arm} in the table of panel {title}")
      style = STYLE[names.get(arm, arm)]
      if arm in constant:
        ax.axhline(
          float(rows["tau"].iloc[0]),
          color=str(style["color"]),
          linestyle=str(style["linestyle"]),
          linewidth=1.2,
          label=str(style["label"]),
          zorder=2,
        )
      else:
        ax.plot(
          rows[x],
          rows["tau"],
          linewidth=1.4,
          markersize=3.2,
          markeredgecolor="white",
          markeredgewidth=0.4,
          zorder=4,
          **style,
        )
    for arm, style in TRUTHS.items():
      rows = table[table["estimator"] == arm].sort_values(x)
      if rows.empty and arm == "truth":
        raise SystemExit(f"no truth in the table of panel {title}")
      if not rows.empty:
        ax.plot(
          rows[x],
          rows["tau"],
          color="#191919",
          linewidth=1.0,
          zorder=3,
          **style,
        )
    ax.set_xlabel(label, fontsize=8)
    ax.set_title(title, fontsize=9)
    tidy(ax)
  axes[0].set_ylabel("Kendall's tau", fontsize=8)
  found = {}
  for ax in axes:
    for handle, text in zip(*ax.get_legend_handles_labels(), strict=True):
      found.setdefault(text, handle)
  order = [
    str(s["label"])
    for s in (*TRUTHS.values(), *STYLE.values())
    if s["label"] in found
  ]
  fig.legend(
    [found[text] for text in order],
    order,
    loc="lower center",
    ncol=3,
    fontsize=7.5,
    frameon=False,
    handlelength=2.4,
    columnspacing=1.6,
    handletextpad=0.5,
  )
  fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.5)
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
  for command in (kl, members):
    command.add_argument(
      "--vine",
      choices=list(VINES),
      default=None,
      help="the vine to draw, for a table that has both",
    )
  stations = commands.add_parser("stations", help="gain per station")
  reliability = commands.add_parser(
    "reliability", help="observed against predicted tau"
  )
  reliability.add_argument("--pair", default=TEMPERATURE_HUMIDITY)
  for command in (stations, reliability):
    command.add_argument("--context-length", type=int, default=730)
    command.add_argument("--vine", choices=list(VINES), default="orders")
  months = commands.add_parser("months", help="tau by month")
  dependence = commands.add_parser(
    "dependence", help="tau against the covariates, simulations"
  )
  for command in (months, dependence):
    command.add_argument("--vine", choices=list(VINES), default="orders")
  for command in (kl, members, stations, reliability, months, dependence):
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
      vine=args.vine,
    )
  elif args.command == "members":
    fig = draw_members(table, d=args.d, n=args.n, vine=args.vine)
  elif args.command == "stations":
    fig = draw_stations(
      table, context_length=args.context_length, vine=args.vine
    )
  elif args.command == "months":
    fig = draw_months(table, vine=args.vine)
  elif args.command == "dependence":
    series = pd.read_csv(args.table.with_name("panel_b.csv"))
    fig = draw_dependence(table, series, vine=args.vine)
  else:
    fig = draw_reliability(
      table,
      pd.read_csv(args.table.with_name("spread.csv")),
      context_length=args.context_length,
      pair=args.pair,
      vine=args.vine,
    )
  args.out.parent.mkdir(parents=True, exist_ok=True)
  # A fixed creation date, so that the same table gives the same file.
  fig.savefig(args.out, metadata={"CreationDate": None})
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
