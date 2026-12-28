"""The paper README's summary commands, run on the cells the jobs will write.

Each stub folder holds exactly the arms its prepared job leaves (WS-ARM's
``folds10-prepared/listing.tsv`` and the d = 20 package): the 10-fold or
20-fold vine added beside a chain-only cell whose own vine stays pending,
old-source cells superseded by whole reruns, the S4 reruns and S5's full
run. The commands are read from ``scripts/paper/README.md`` itself, so a
command that drifts from the jobs fails here rather than on the first read.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from npcc.experiments.summary import cli
from tests.experiments._study_cells import Ratios, write_cell

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "scripts" / "paper" / "README.md"
TABPFN = "tabpfn-quantiles"


def _const(value: float, k: int = 1, m: int = 8) -> np.ndarray:
  return np.full((k, m), -value)


def _command(
  study: str,
  runs: Path,
  out: Path,
  *,
  constant: bool = False,
  s2_summary: Path | None = None,
) -> list[str]:
  """The README's ``npcc-summary STUDY`` command, on ``runs`` and ``out``.

  The first one, or with ``constant`` the first that reads the constant
  copulas (``--arm constant``); its ``--s2-summary``, if any, reads
  ``s2_summary``.
  """
  text = README.read_text()
  for block in text.split("```bash\n")[1:]:
    code = block.split("```", 1)[0].replace("\\\n", " ")
    for line in code.splitlines():
      if not line.startswith(f"npcc-summary {study} "):
        continue
      if "--pseudo-obs" in line or ("--arm constant" in line) != constant:
        continue
      line = line.replace("$R", str(runs))
      line = line.replace("configs/", f"{ROOT / 'configs'}/")
      argv = shlex.split(line)[1:]
      at = argv.index("--out")
      argv[at + 1] = str(out)
      if "--s2-summary" in argv:
        assert s2_summary is not None, "the command reads S2's summary"
        argv[argv.index("--s2-summary") + 1] = str(s2_summary)
      if study in cli.HOLDING_STUDIES:
        # The stub folders hold a few of the configurations' cells, so every
        # d is incomplete; the tables read them on request.
        argv.append("--include-incomplete-d")
      return argv
  raise AssertionError(f"the README has no npcc-summary {study} command")


def _arms(
  *labels: str, value: float = 0.2, k: int = 1, backend: str = TABPFN
) -> dict[tuple[str, str], Ratios]:
  """Done arms: each label on ``backend``, beside the independence copula."""
  out: dict[tuple[str, str], Ratios] = {
    ("independence", "none"): (_const(0.9), _const(0.6)),
  }
  for label in labels:
    out[(label, backend)] = (_const(value, k), _const(0.1, k))
  return out


def _s1(runs: Path) -> None:
  """S1 at d = 10 and 20 in its six directories.

  Replicates 0 and 1 at both d in ``s1``, replicate 1 at d = 10 rebuilt on
  the stored vine's card; replicate 2 at d = 10 an old-source cell rerun
  whole; vm2's replicates 3 to 5 at d = 10: one moved to Baobab for its
  vine, one old-source cell rerun on vm2, one read from vm2's copy as it
  is.
  """
  for rep in (0, 1):
    for d, vine in ((10, "vine-folds10"), (20, "vine-folds20")):
      if (rep, d) == (1, 10):
        continue
      write_cell(
        runs / "s1",
        {**_arms("chain", value=0.5, k=5), **_arms(vine, k=5)},
        pending=[("vine", TABPFN)],
        rep=rep,
        d=d,
        n=1000,
      )
  # Replicate 1 at d = 10: a one-direction vine from another card (here
  # 0.9), rebuilt on the stored vine's card into a copy of the cell.
  rebuilt = {**_arms("chain", value=0.5, k=5), **_arms("vine-folds10", k=5)}
  for root, onedir in (("s1", 0.9), ("s1-rebuild-samecard", 0.3)):
    write_cell(
      runs / root,
      {**rebuilt, **_arms("vine-folds10-onedir", value=onedir)},
      pending=[("vine", TABPFN)],
      rep=1,
      d=10,
      n=1000,
    )
  # Replicate 2 at d = 10: computed by the old source with its own vine,
  # then rerun whole into the fresh directory.
  write_cell(
    runs / "s1",
    {**_arms("chain", value=0.5, k=5), **_arms("vine", value=9.0, k=5)},
    rep=2,
    d=10,
    n=1000,
  )
  write_cell(
    runs / "s1-folds10-rerun",
    {**_arms("chain", value=0.5, k=5), **_arms("vine-folds10", k=5)},
    pending=[("vine", TABPFN)],
    rep=2,
    d=10,
    n=1000,
  )
  # Replicate 3: vm2 computed the chain, its own vine pending and no
  # 10-fold vine; the cell moved to Baobab, which added both trainings.
  write_cell(
    runs / "s1-vm2",
    _arms("chain", value=0.5, k=5),
    pending=[("vine", TABPFN)],
    rep=3,
    d=10,
    n=1000,
  )
  write_cell(
    runs / "s1-vm2moved-nori-d10",
    {
      **_arms("chain", value=0.5, k=5),
      **_arms("vine-folds10", k=5),
      **_arms("vine-folds10-onedir", value=0.3),
    },
    pending=[("vine", TABPFN)],
    rep=3,
    d=10,
    n=1000,
  )
  # Replicate 4: an old-source cell on vm2, rerun whole there.
  write_cell(
    runs / "s1-vm2",
    {**_arms("chain", value=0.5, k=5), **_arms("vine", value=9.0, k=5)},
    rep=4,
    d=10,
    n=1000,
  )
  write_cell(
    runs / "s1-vm2-folds10-rerun",
    {**_arms("chain", value=0.5, k=5), **_arms("vine-folds10", k=5)},
    pending=[("vine", TABPFN)],
    rep=4,
    d=10,
    n=1000,
  )
  # Replicate 5: read from vm2's copy, its 10-fold vine added on vm2.
  write_cell(
    runs / "s1-vm2",
    {**_arms("chain", value=0.5, k=5), **_arms("vine-folds10", k=5)},
    pending=[("vine", TABPFN)],
    rep=5,
    d=10,
    n=1000,
  )


def test_s1_reads_one_vine_across_d_from_the_readme_command(
  tmp_path: Path,
) -> None:
  """S1's README command must read the 10-fold vine at d = 10 and the
  20-fold one at d = 20 as one vine, each rerun, moved or rebuilt cell in
  place of the copy it supersedes, and the one-direction vine as its own
  arm, the same-card rebuild's rather than the other card's. Read
  without the adoption, every S1 table would lack its vine; without a
  directory or its supersede pair, a replicate would be missing or the
  summary would refuse a key held twice."""
  runs, out = tmp_path / "R", tmp_path / "s1"
  _s1(runs)
  assert cli.main(_command("s1", runs, out)) == 0
  figure = pd.read_csv(out / "figure_s1a.csv")
  vine = figure[(figure["arm"] == "vine") & (figure["metric"] == "kl")]
  assert sorted(set(vine["d"])) == [10, 20]
  assert vine["mean"].to_numpy() == pytest.approx(0.2)
  assert vine.groupby("d")["units"].max().to_dict() == {10: 6, 20: 2}
  trained = vine.groupby("d")["vine_training"].agg(set).to_dict()
  assert trained == {10: {"folds10"}, 20: {"folds20"}}
  assert not pd.read_csv(out / "table_s1b_stored_vine.csv").empty
  assert pd.read_csv(out / "adoption_refused.csv").empty
  onedir = figure[
    (figure["arm"] == "vine-folds10-onedir") & (figure["metric"] == "kl")
  ]
  assert onedir["units"].tolist() == [2]
  assert onedir["mean"].tolist() == pytest.approx([0.3])
  manifest = json.loads((out / "manifest.json").read_text())
  superseded = {Path(e["old"]).name for e in manifest["superseded"]}
  assert superseded == {"s1", "s1-vm2"}
  assert len(manifest["superseded"]) == 4


def _s2_densities(runs: Path) -> None:
  """The vine densities' pass on S2: the added arms alone, replicates 0-2."""
  densities = {
    **_arms("vine-folds10-onedir", value=0.3),
    **_arms("vine-folds10-orders", value=0.25),
  }
  del densities[("independence", "none")]
  for rep in (0, 1, 2):
    folder = "s2-8192-folds10-rerun" if rep == 2 else "s2-8192"
    write_cell(
      runs / "s2-onedir-8d71897" / folder,
      densities,
      rep=rep,
      setting="unconditional",
    )


def _s2_constant(runs: Path) -> None:
  """S2's cells, replicate 2 rerun, and its two later passes."""
  _s2_densities(runs)
  for rep in (0, 1, 2):
    base = {
      **_arms("chain", value=0.5),
      **_arms("vine-folds10"),
      ("vine", "tll"): (_const(0.3), _const(0.15)),
    }
    for folder in ("s2-8192", "s2-8192-folds10-rerun")[: 1 + (rep == 2)]:
      write_cell(
        runs / folder,
        base,
        pending=[("vine", TABPFN)],
        rep=rep,
        setting="unconditional",
      )
    write_cell(
      runs / "constant-20261226" / "s2",
      {**base, ("constant", "tll-vine"): (_const(0.35), _const(0.15))},
      pending=[("vine", TABPFN)],
      rep=rep,
      setting="unconditional",
    )


def test_s1_reads_the_constant_copulas_beside_the_same_card_rebuild(
  tmp_path: Path,
) -> None:
  """The constant passes write copies of the cells they cover: Baobab's
  pass of 2026-12-26 for Baobab's cells, moved ones included, and vm2's
  for vm2's copies. S1's README command with the constant copulas must
  read only their constant rows, beside the cells its inputs give: read
  in a cell's place, the main pass's copy of the same-card rebuild's cell
  would bring back the other card's one-direction vine (here 0.9), and a
  copy made before a refit would hide its one-direction vine. The
  rebuild's own constant pass must win over the main pass's copy, and
  without that supersede pair the summary would refuse a key held twice.
  It reads S2's summary for Table S1-d's control, and names it in the
  manifest."""
  runs, out = tmp_path / "R", tmp_path / "s1"
  _s1(runs)
  base = {**_arms("chain", value=0.5, k=5), **_arms("vine-folds10", k=5)}
  constant = {("constant", "vine"): (_const(0.35), _const(0.1))}
  for folder, rep, onedir in (
    ("constant-20261226/s1", 0, None),
    ("constant-20261226/s1", 1, 0.9),
    ("constant-20261226/s1", 2, None),
    ("constant-20261226/s1", 3, 0.3),
    ("constant-20261226-s1vm2", 5, None),
  ):
    arms = {**base, **constant}
    if onedir is not None:
      arms.update(_arms("vine-folds10-onedir", value=onedir))
    write_cell(
      runs / folder,
      arms,
      pending=[("vine", TABPFN)],
      rep=rep,
      d=10,
      n=1000,
    )
  folder = runs / "constant-samecard-20261226-tabpfn" / "s1"
  # The rebuild's own pass: its copy, with the rebuild's one-direction vine.
  write_cell(
    folder,
    {**base, **constant, **_arms("vine-folds10-onedir", value=0.3)},
    pending=[("vine", TABPFN)],
    rep=1,
    d=10,
    n=1000,
  )
  _s2_constant(runs)
  s2 = tmp_path / "s2"
  assert cli.main(_command("s2", runs, s2, constant=True)) == 0
  argv = _command("s1", runs, out, constant=True, s2_summary=s2)
  assert cli.main(argv) == 0
  figure = pd.read_csv(out / "figure_s1a.csv")
  kl = figure[figure["metric"] == "kl"]
  held = kl[kl["arm"] == "constant-vine"]
  assert held["units"].tolist() == [5]
  onedir = kl[kl["arm"] == "vine-folds10-onedir"]
  assert onedir["mean"].tolist() == pytest.approx([0.3])
  vine = kl[kl["arm"] == "vine"]
  assert vine.groupby("d")["units"].max().to_dict() == {10: 6, 20: 2}
  s1d = pd.read_csv(out / "table_s1d.csv")
  # The independence references' rows sit beside the constant copulas'.
  constants = s1d["arm"].str.startswith("constant")
  s1d = s1d[(s1d["metric"] == "kl") & constants].set_index("versus")
  assert s1d.loc["onedir", "units"] == 2
  assert s1d.loc["onedir", "mean"] == pytest.approx(0.35 - 0.3)
  assert s1d.loc["chain", "units"] == 5
  assert (out / "table_s1d_s2.csv").exists()
  # S2 holds the vine S1 reads, so the chain less it has its control too.
  assert (out / "table_s1b_s2.csv").exists()
  chain_vine = pd.read_csv(s2 / "chain_vine.csv")
  assert set(chain_vine["vine"]) == {"vine-folds10-onedir"}
  assert set(chain_vine["units"]) == {3}
  overlays = pd.read_csv(out / "constant_overlays.csv")
  assert set(overlays["status"]) == {"read"}
  assert len(overlays) == 5
  assert pd.read_csv(out / "hidden_arms.csv").empty
  manifest = json.loads((out / "manifest.json").read_text())
  assert manifest["s2_summary"]["dir"] == str(s2.resolve())


def test_s2_reads_the_ten_fold_vine_and_keeps_the_tll_reference(
  tmp_path: Path,
) -> None:
  """S2's cells hold the 10-fold vine, their own vine pending; read without
  adopting it, Table S2 would have no vine. Its reference is the constant
  copulas' TLL vine from the constant pass's copies: read against the
  runner's own TLL vine, S2 would use another implementation than every
  other study, and read without the copies, its differences are blank."""
  runs, out = tmp_path / "R", tmp_path / "s2"
  for rep in (0, 1):
    arms = {
      **_arms("chain", value=0.5),
      **_arms("vine-folds10"),
      ("vine", "tll"): (_const(0.3), _const(0.15)),
    }
    write_cell(
      runs / "s2-8192",
      arms,
      pending=[("vine", TABPFN)],
      rep=rep,
      setting="unconditional",
    )
  old = {**_arms("chain", value=0.5), **_arms("vine", value=9.0)}
  old[("vine", "tll")] = (_const(0.3), _const(0.15))
  write_cell(runs / "s2-8192", old, rep=2, setting="unconditional")
  rerun = {**_arms("chain", value=0.5), **_arms("vine-folds10")}
  rerun[("vine", "tll")] = (_const(0.3), _const(0.15))
  write_cell(
    runs / "s2-8192-folds10-rerun",
    rerun,
    pending=[("vine", TABPFN)],
    rep=2,
    setting="unconditional",
  )
  assert cli.main(_command("s2", runs, out)) == 0
  table = pd.read_csv(out / "table_s2.csv")
  kl = table[table["metric"] == "kl"].set_index("arm")
  assert kl.loc["vine", "units"] == 3
  assert kl.loc["vine", "mean"] == pytest.approx(0.2)
  assert np.isnan(kl.loc["vine", "diff_mean"])
  for rep in (0, 1, 2):
    arms = {
      **_arms("chain", value=0.5),
      **_arms("vine-folds10"),
      ("vine", "tll"): (_const(0.3), _const(0.15)),
      ("constant", "tll-vine"): (_const(0.35), _const(0.15)),
    }
    write_cell(
      runs / "constant-20261226" / "s2",
      arms,
      pending=[("vine", TABPFN)],
      rep=rep,
      setting="unconditional",
    )
  _s2_densities(runs)
  out = tmp_path / "s2-constant"
  assert cli.main(_command("s2", runs, out, constant=True)) == 0
  table = pd.read_csv(out / "table_s2.csv")
  kl = table[table["metric"] == "kl"].set_index("arm")
  assert kl.loc["vine", "units"] == 3
  assert kl.loc["vine", "diff_mean"] == pytest.approx(0.2 - 0.35)
  assert kl.loc["constant-tll-vine", "diff_mean"] == pytest.approx(0.0)
  assert kl.loc["vine-tll", "mean"] == pytest.approx(0.3)


def test_s4_reads_each_ablation_with_its_own_training(tmp_path: Path) -> None:
  """S4 reads S1's and the slice's vine on 10 folds (Figure S4-b), the
  simplified vine on 10 folds against S1's (Table S4-c), and S4-a's three
  trainings side by side, of the vine and of the chain: adopting the
  10-fold vine everywhere would drop the in-sample and 5-fold vines S4-a
  compares, adopting it nowhere would leave S4-b and S4-c without a vine,
  and a chain read from the wrong part would compare it with itself."""
  runs, out = tmp_path / "R", tmp_path / "s4"
  _s1(runs)
  for rep in (0, 1, 2):
    write_cell(
      runs / "s4-k",
      {**_arms("chain", value=0.5, k=7), **_arms("vine-folds10", k=7)},
      pending=[("vine", TABPFN)],
      rep=rep,
      d=10,
      n=1000,
    )
    write_cell(
      runs / "s4-svine",
      _arms("svine-folds10", value=0.25, k=5),
      pending=[("svine", TABPFN)],
      rep=rep,
      d=10,
      n=1000,
    )
    write_cell(
      runs / "s4-pit",
      {**_arms("chain", value=0.7), **_arms("vine", value=0.45)},
      rep=rep,
      d=10,
      n=1000,
      pit_folds=1,
    )
    write_cell(
      runs / "s4-pit5",
      {**_arms("chain", value=0.5), **_arms("vine", value=0.3)},
      rep=rep,
      d=10,
      n=1000,
    )
  assert cli.main(_command("s4", runs, out)) == 0
  s4a = pd.read_csv(out / "table_s4a.csv")
  s4a = s4a[s4a["metric"] == "kl"].set_index(["decomposition", "comparison"])
  assert set(s4a["units"]) == {3}
  vine, chain = s4a.loc["vine"], s4a.loc["chain"]
  assert vine.loc["insample-folds10", "mean"] == pytest.approx(0.25)
  assert vine.loc["insample-folds5", "mean"] == pytest.approx(0.15)
  assert vine.loc["folds10-folds5", "mean"] == pytest.approx(-0.1)
  assert chain.loc["insample-folds10", "mean"] == pytest.approx(0.2)
  assert chain.loc["insample-folds5", "mean"] == pytest.approx(0.2)
  assert chain.loc["folds10-folds5", "mean"] == pytest.approx(0.0)
  levels = pd.read_csv(out / "table_s4a_trainings.csv")
  assert set(levels["training"]) == {"insample", "folds10", "folds5"}
  assert set(levels["decomposition"]) == {"vine", "chain"}
  curve = pd.read_csv(out / "figure_s4b.csv")
  vine = curve[(curve["arm"] == "vine") & (curve["metric"] == "kl")]
  assert sorted(set(vine["k"])) == [1, 2, 3, 4, 5, 6, 7]
  agreement = pd.read_csv(out / "s4b_agreement.csv")
  assert "vine" in set(agreement["decomposition"])
  s4c = pd.read_csv(out / "table_s4c.csv").set_index("metric")
  assert s4c.loc["kl", "units"] == 3
  assert s4c.loc["kl", "mean"] == pytest.approx(-0.05)
  refused = pd.read_csv(out / "adoption_refused.csv")
  assert refused.empty


def test_s5_reads_the_vine_trained_by_d(tmp_path: Path) -> None:
  """S5's full run fits the vine on 10 folds at d <= 10 and on 20 at
  d = 20; Figure S5 must set one vine beside the chain at every d, its
  training named."""
  runs, out = tmp_path / "R", tmp_path / "s5"
  for d, vine in ((5, "vine-folds10"), (20, "vine-folds20")):
    write_cell(
      runs / "s5-6e1ffd2",
      {**_arms("chain", value=0.5), **_arms(vine)},
      d=d,
      n=1000,
      arm_timing=True,
    )
  assert cli.main(_command("s5", runs, out)) == 0
  figure = pd.read_csv(out / "figure_s5.csv", keep_default_na=False)
  fit = figure[(figure["quantity"] == "fit")]
  vine = fit[fit["decomposition"] == "vine"].set_index("d")["training"]
  assert vine.to_dict() == {5: "folds10", 20: "folds20"}
  manifest = json.loads((out / "manifest.json").read_text())
  assert [entry["label"] for entry in manifest["adopt"]] == [
    "vine-folds10",
    "vine-folds20",
  ]
