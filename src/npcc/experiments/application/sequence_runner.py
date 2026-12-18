"""Chronological forecasts, verification and replay for the A3 study.

The first pass forecasts each response and stores the native quantile
tables. The second pass computes conditional ranks using only earlier,
verified marginal PITs. The final pass can then use verified ranks
to forecast each test issue independently. All passes retain time slots.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from pyvinecopulib.core.extend import to_numpy

from npcc import (
  ForecastDistribution,
  NativeQuantiles,
  SequenceContext,
  SequenceMargin,
  SequenceRosenblattVinecop,
  create_sequence_backend,
)
from npcc.experiments.application.config import ResponseSpec
from npcc.experiments.application.data import (
  data_sha256,
  file_sha256,
  station_ids,
  verify_data,
)
from npcc.experiments.application.runner import check_free_space
from npcc.experiments.application.scores import crps_from_quantiles
from npcc.experiments.application.sequence_data import (
  DERIVED,
  LEADS,
  MODELED,
  load_panels,
)
from npcc.experiments.application.sequence_scores import (
  baseline_copula,
  score_block,
  summarize,
)
from npcc.experiments.application.store import _unit, station_dir

if TYPE_CHECKING:
  from collections.abc import Iterator
  from pathlib import Path

  from npcc import SequenceBackend
  from npcc.experiments.application.runner import RunOptions
  from npcc.experiments.application.sequence_data import (
    SequenceConfig,
    StationPanel,
  )

_SPECS = (
  ResponseSpec("identity"),
  ResponseSpec("logit", scale=100.0, boundary_nudge=0.05),
  ResponseSpec("identity"),
)
_ARMS = ("a3", "gaussian", "independence")
_H = len(LEADS)
_REPORT = (np.arange(199) + 0.5) / 199
_EPS = 1e-6


def _batches(indices: np.ndarray, size: int) -> Iterator[np.ndarray]:
  for start in range(0, len(indices), size):
    yield indices[start : start + size]


def _signature(cfg: SequenceConfig) -> str:
  hashes = (
    verify_data(cfg.data_dir) if cfg.verify else data_sha256(cfg.data_dir)
  )
  if not cfg.model_path.is_file():
    raise FileNotFoundError(
      f"sequence.model_path must be a local TS-ICL v2 checkpoint; got {cfg.model_path}"
    )
  try:
    release = version("tsicl")
  except PackageNotFoundError:
    release = None
  return json.dumps(
    {
      "schema": "a3-v2",
      "config": asdict(cfg),
      "inputs": hashes,
      "tsicl": release,
      "checkpoint_sha256": file_sha256(cfg.model_path),
      "torch": str(torch.__version__),
      "precision": "fp32",
      "modeled": MODELED,
      "derived": DERIVED,
      "transforms": [asdict(s) for s in _SPECS],
      "eps": _EPS,
      "smoothing": 0.0,
      "min_slope": 0.01,
      "levels": _REPORT.tolist(),
      "structure": "T root, R|T and P|T, non-simplified",
      "pits": "chronological",
    },
    default=str,
    sort_keys=True,
    indent=2,
  )


def _prepare(
  path: Path, panel: StationPanel, signature: str, *, create: bool
) -> None:
  if create and not path.exists():
    with _unit(path) as tmp:
      (tmp / "run.json").write_text(signature)
      pd.DataFrame(
        {
          "station": panel.station,
          "issue": np.repeat(panel.issue, _H),
          "lead_hours": np.tile(panel.leads, len(panel.issue)),
          "valid": panel.valid.ravel(),
          "source_row": panel.row.ravel(),
          "available_at": panel.available_at.ravel(),
          "available": panel.available.ravel(),
          "shifted": panel.shifted.ravel(),
          "ensemble_lead": panel.ensemble_lead.ravel(),
          "split": np.repeat(
            np.where(
              panel.train, "train", np.where(panel.test, "test", "context")
            ),
            _H,
          ),
        }
      ).to_parquet(tmp / "cases.parquet", index=False)
  if (
    not (path / "run.json").is_file()
    or (path / "run.json").read_text() != signature
    or not (path / "cases.parquet").is_file()
  ):
    raise ValueError(
      f"{path} must contain a complete matching A3 run; run margins in a new directory"
    )


def _block(base: Path, panel: StationPanel, idx: np.ndarray) -> Path:
  return base / str(panel.issue[idx[0]].astype("datetime64[D]"))


def _finish(
  path: Path,
  panel: StationPanel,
  idx: np.ndarray,
  start: float,
  engine: SequenceBackend,
) -> None:
  info = {
    "stage": path.parent.name,
    "station": panel.station,
    "issues": [str(d) for d in panel.issue[idx]],
    "leads": panel.leads,
    "seconds": perf_counter() - start,
    "device": str(engine.device),
    "engine": engine.identity,
    "files": {f.name: file_sha256(f) for f in path.iterdir()},
  }
  (path / "block.json").write_text(json.dumps(info))


def _verify(path: Path, panel: StationPanel, idx: np.ndarray) -> None:
  if not (path / "block.json").is_file():
    raise ValueError(f"A3 block must be complete; got {path}")
  info = json.loads((path / "block.json").read_text())
  if (
    info.get("stage") != path.parent.name
    or info["issues"] != [str(d) for d in panel.issue[idx]]
    or info["leads"] != list(panel.leads)
    or info["station"] != panel.station
  ):
    raise ValueError(
      f"A3 block must match stage, station, issue and lead; got {path}"
    )
  for name, digest in info["files"].items():
    if not (path / name).is_file() or file_sha256(path / name) != digest:
      raise ValueError(
        f"A3 block must match the stored digest for {path / name}"
      )


def _skip(
  path: Path, panel: StationPanel, idx: np.ndarray, resume: bool
) -> bool:
  if not path.exists():
    return False
  if not resume:
    raise FileExistsError(f"{path} already exists; use --resume")
  _verify(path, panel, idx)
  return True


def _eligible(
  panel: StationPanel, cfg: SequenceConfig, values: np.ndarray
) -> np.ndarray:
  # Calculate eligibility using only previously verified rows. The
  # current observations enter evaluation only after the forecast.
  result = np.zeros(len(panel.issue), dtype=bool)
  for ix in _batches(np.flatnonzero((panel.row >= 0).any(1)), cfg.block_size):
    past = panel.history(values, ix, cfg.context_length)
    result[ix] = np.isfinite(past).all(-1).sum(1) >= cfg.min_history
  return result


def _keys(panel: StationPanel, idx: np.ndarray) -> dict[str, np.ndarray]:
  return {
    "station": np.full(len(idx) * _H, panel.station),
    "issue": np.repeat(panel.issue[idx], _H),
    "lead_hours": np.tile(panel.leads, len(idx)),
    "valid": panel.valid[idx].ravel(),
    "shifted": panel.shifted[idx].ravel(),
    "source_row": panel.row[idx].ravel(),
    "available": panel.available[idx].ravel(),
  }


def _ranks(p: torch.Tensor, name: str) -> np.ndarray:
  if not ((p > 0) & (p < 1)).all():
    raise ValueError(
      f"{name} must return finite interior PITs; inspect its tails"
    )
  return to_numpy(p)


def _margins(
  panel: StationPanel,
  cfg: SequenceConfig,
  engine: SequenceBackend,
  idx: np.ndarray,
  tmp: Path,
) -> None:
  history = panel.history(panel.y, idx, cfg.context_length)
  known = torch.as_tensor(
    panel.known(idx, cfg.context_length), device=engine.device
  )
  avail = panel.available[idx]
  keys = _keys(panel, idx)
  forecasts = []
  tables = []
  for j, (name, spec) in enumerate(zip(MODELED, _SPECS, strict=True)):
    margin = SequenceMargin(backend=engine, transform=spec.transform, eps=_EPS)
    context = SequenceContext(
      target_history=torch.as_tensor(
        spec.to_model(history[..., j], name), device=engine.device
      ),
      known_covariates=known,
    )
    dist = margin.forecast(context, horizon=_H)
    native = dist.native_quantiles
    if tables and not torch.equal(tables[0].levels, native.levels):
      raise ValueError(
        "A3 weather margins must share native probability levels"
      )
    tables.append(native)
    # A missing slot never supplies a score. Query the median there to
    # keep the model inputs and transforms finite before masking outputs.
    y = spec.to_model(panel.y[idx, :, j], name)
    obs = torch.as_tensor(y, device=engine.device)
    level = torch.full_like(obs, 0.5)
    obs = torch.where(
      torch.as_tensor(avail, device=engine.device), obs, dist.icdf(level)
    )
    pit = _ranks(dist.cdf(obs), name)
    logpdf = to_numpy(dist.logpdf(obs)) - spec.log_scale
    probs = torch.as_tensor(_REPORT, device=engine.device).expand(
      *obs.shape, -1
    )
    q = to_numpy(dist.icdf(probs)) * spec.scale
    if not np.isfinite(logpdf[avail]).all() or not np.isfinite(q).all():
      raise ValueError(f"{name} must return finite predictions")
    crps = crps_from_quantiles(
      panel.y[idx, :, j].ravel(), q.reshape(-1, len(_REPORT)), _REPORT
    )
    forecasts.append(
      pd.DataFrame(
        {
          **keys,
          "variable": name,
          "pit": np.where(avail, pit, np.nan).ravel(),
          "logpdf": np.where(avail, logpdf, np.nan).ravel(),
          "crps": np.where(avail.ravel(), crps, np.nan),
          "quantiles": list(q.reshape(-1, len(_REPORT))),
        }
      )
    )
  pd.concat(forecasts, ignore_index=True).to_parquet(
    tmp / "predictions.parquet", index=False
  )
  np.savez(
    tmp / "native.npz",
    levels=to_numpy(tables[0].levels),
    values=np.stack([to_numpy(t.values) for t in tables], axis=2),
    report_levels=_REPORT,
  )


def _predictions(
  path: Path, panel: StationPanel, idx: np.ndarray
) -> pd.DataFrame:
  _verify(path, panel, idx)
  frame = pd.read_parquet(path / "predictions.parquet")
  key = ["station", "issue", "lead_hours", "variable"]
  expected = pd.DataFrame(_keys(panel, idx)).merge(
    pd.DataFrame({"variable": MODELED}), how="cross"
  )
  # Reorder stored rows by physical keys, including the response.
  keyed = frame.set_index(key)
  if not keyed.index.is_unique or len(keyed) != len(expected):
    raise ValueError(
      f"{path} predictions must have one row per issue, lead and variable"
    )
  ordered = keyed.loc[pd.MultiIndex.from_frame(expected[key])].reset_index()
  assert isinstance(ordered, pd.DataFrame)
  return ordered


def _replay(
  panel: StationPanel,
  cfg: SequenceConfig,
  engine: SequenceBackend,
  idx: np.ndarray,
  pits: np.ndarray,
) -> np.ndarray:
  history = panel.history(pits, idx, cfg.context_length)
  tree = SequenceRosenblattVinecop.first_tree(
    torch.as_tensor(history, device=engine.device),
    backend=engine,
    x=torch.as_tensor(
      panel.known(idx, cfg.context_length), device=engine.device
    ),
  )
  # A3 isolates each lead. Fill absent evaluation arguments only, then
  # discard all ranks at those slots before they can enter a later history.
  observed = pits[idx]
  ok = np.isfinite(observed).all(-1)
  arguments = np.where(ok[..., None], observed, 0.5)
  z = tree.rosenblatt(torch.as_tensor(arguments[:, None], device=engine.device))
  return np.where(ok[..., None], _ranks(z[:, 0, :, 1:], "first tree"), np.nan)


def _uniforms(
  panel: StationPanel, cfg: SequenceConfig, idx: np.ndarray
) -> np.ndarray:
  # Each draw corresponds to the same three consecutive random numbers
  # even when issue blocks or backend batches change.
  values = np.empty((len(idx), cfg.n_draws, _H, 3))
  for i, origin in enumerate(idx):
    day = int(panel.issue[origin].astype("datetime64[D]").astype(int))
    for j, h in enumerate(LEADS):
      rng = np.random.default_rng([cfg.base_seed, panel.station, day, h])
      values[i, :, j] = rng.uniform(1e-12, 1 - 1e-12, (cfg.n_draws, 3))
  return values


def _draws(
  levels: np.ndarray,
  knots: np.ndarray,
  uniforms: np.ndarray,
  device: torch.device,
) -> np.ndarray:
  draws = np.empty_like(uniforms)
  probs = torch.as_tensor(levels, device=device)
  for j, spec in enumerate(_SPECS):
    dist = ForecastDistribution(
      NativeQuantiles(
        values=torch.as_tensor(knots[:, :, j], device=device), levels=probs
      ),
      transform=spec.transform,
      eps=_EPS,
    )
    u = torch.as_tensor(uniforms[..., j].transpose(0, 2, 1), device=device)
    draws[..., j] = to_numpy(dist.icdf(u)).transpose(0, 2, 1) * spec.scale
  return draws


def _forecast_block(
  path: Path,
  panel: StationPanel,
  cfg: SequenceConfig,
  engine: SequenceBackend,
  idx: np.ndarray,
  pits: np.ndarray,
  ranks: np.ndarray,
  logpdf: np.ndarray,
  knots: np.ndarray,
  levels: np.ndarray,
  arms: tuple[str, ...],
  options: RunOptions,
) -> None:
  todo = [
    arm
    for arm in arms
    if not _skip(_block(path / arm, panel, idx), panel, idx, options.resume)
  ]
  if not todo:
    return
  device = engine.device
  uniforms = _uniforms(panel, cfg, idx)
  for arm in todo:
    unit = _block(path / arm, panel, idx)
    check_free_space(path, options.min_free_gb, str(unit))
    start = perf_counter()
    if arm == "a3":
      length = cfg.context_length
      vine = SequenceRosenblattVinecop.from_data(
        torch.as_tensor(panel.history(pits, idx, length), device=device),
        backend=engine,
        x=torch.as_tensor(panel.known(idx, length), device=device),
        conditional_history=torch.as_tensor(
          panel.history(ranks, idx, length), device=device
        ),
      )
      logcop = to_numpy(
        vine.logpdf(torch.as_tensor(pits[idx, None], device=device))
      )[:, 0]
      sims = _ranks(
        vine.inverse_rosenblatt(torch.as_tensor(uniforms, device=device)),
        "vine",
      )
    else:
      logcop, sims = baseline_copula(panel, pits, idx, uniforms, arm=arm)
    draws = _draws(levels, knots, sims, device)
    frame, weather = score_block(
      panel, idx, uniforms, logcop, draws, logpdf, arm=arm
    )
    with _unit(unit) as tmp:
      frame.to_parquet(tmp / "scores.parquet", index=False)
      if cfg.save_draws:
        np.savez(
          tmp / "draws.npz",
          values=weather.astype(np.float32),
          variables=(*MODELED, *DERIVED),
          issue=panel.issue[idx],
          lead_hours=panel.leads,
          valid=panel.valid[idx],
          source_row=panel.row[idx],
        )
      _finish(tmp, panel, idx, start, engine)


def _station(
  stage: str,
  panel: StationPanel,
  cfg: SequenceConfig,
  engine: SequenceBackend | None,
  path: Path,
  options: RunOptions,
  arms: tuple[str, ...],
  lines: list[str],
  scores: list[pd.DataFrame],
  margins: list[pd.DataFrame],
) -> None:
  base = path / "margins"
  pits = np.full_like(panel.y, np.nan)
  ix = np.flatnonzero(_eligible(panel, cfg, panel.y))
  lines.append(
    f"station {panel.station} margin history eligible {len(ix)}/{len(panel.issue)}"
  )
  if not len(ix):
    raise ValueError(
      f"station {panel.station} must have enough history for a margin"
    )
  for idx in _batches(ix, cfg.block_size):
    unit = _block(base, panel, idx)
    if stage == "margins":
      assert engine is not None
      if not _skip(unit, panel, idx, options.resume):
        start = perf_counter()
        with _unit(unit) as tmp:
          _margins(panel, cfg, engine, idx, tmp)
          _finish(tmp, panel, idx, start, engine)
    else:
      frame = _predictions(unit, panel, idx)
      pits[idx] = frame["pit"].to_numpy().reshape(len(idx), _H, 3)
  if stage == "margins":
    return
  ranks = np.full_like(pits[..., :2], np.nan)
  replay_ix = np.flatnonzero(
    _eligible(panel, cfg, pits) & np.isfinite(pits).any((1, 2))
  )
  for idx in _batches(replay_ix, cfg.block_size):
    unit = _block(path / "ranks", panel, idx)
    if stage == "copulas" and not _skip(unit, panel, idx, options.resume):
      assert engine is not None
      check_free_space(path, options.min_free_gb, str(unit))
      start = perf_counter()
      ranks[idx] = _replay(panel, cfg, engine, idx, pits)
      with _unit(unit) as tmp:
        np.save(tmp / "ranks.npy", ranks[idx])
        _finish(tmp, panel, idx, start, engine)
    else:
      _verify(unit, panel, idx)
      ranks[idx] = np.load(unit / "ranks.npy")
  use = (
    panel.test
    & np.isfinite(pits).all((1, 2))
    & np.isfinite(panel.derived).all((1, 2))
    & _eligible(panel, cfg, ranks)
  )
  lines.append(
    f"station {panel.station} rank replay {len(replay_ix)}, test issues {use.sum()}/{panel.test.sum()}"
  )
  if not use.any():
    raise ValueError(
      f"station {panel.station} has no complete test issues with two trees of history"
    )
  # Retain bounded memory by loading only one block of native tables.
  for idx in _batches(ix, cfg.block_size):
    sel = use[idx]
    if not sel.any():
      continue
    batch = idx[sel]
    unit = _block(base, panel, idx)
    frame = _predictions(unit, panel, idx)
    frame = frame.loc[frame["issue"].isin(panel.issue[batch])]
    if stage == "evaluate":
      margins.append(frame.drop(columns=["quantiles"]))
      for arm in arms:
        block = _block(path / arm, panel, batch)
        _verify(block, panel, batch)
        scores.append(pd.read_parquet(block / "scores.parquet"))
    else:
      assert engine is not None
      with np.load(unit / "native.npz") as data:
        _forecast_block(
          path,
          panel,
          cfg,
          engine,
          batch,
          pits,
          ranks,
          frame["logpdf"].to_numpy().reshape(len(batch), _H, 3),
          data["values"][sel],
          data["levels"],
          arms,
          options,
        )


def run_sequence(
  stage: str, cfg: SequenceConfig, options: RunOptions
) -> list[str]:
  """Run one A3 stage on a deterministic subset of station IDs.

  Parameters
  ----------
  stage : str
      One of preflight, margins, copulas and evaluate.
  cfg : SequenceConfig
      A3 settings for the forecast experiment.
  options : RunOptions
      Run directory, subset and execution settings.

  Returns
  -------
  list of str
      Station coverage counts and progress summaries.
  """
  if stage not in ("preflight", "margins", "copulas", "evaluate"):
    raise ValueError(f"Unknown A3 stage {stage}")
  if options.models not in (None, ("tsicl",)):
    raise ValueError(f"A3 margins must use tsicl; got {options.models}")
  arms = _ARMS if options.arms is None else options.arms
  if not arms or len(set(arms)) != len(arms) or set(arms) - set(_ARMS):
    raise ValueError(f"A3 arms must be a subset of {_ARMS}; got {arms}")
  ids = tuple(
    sorted(set(options.stations or cfg.stations or station_ids(cfg.data_dir)))
  )
  if cfg.stations is not None and not set(ids) <= set(cfg.stations):
    raise ValueError(f"Requested stations must be in {cfg.stations}; got {ids}")
  if options.shard is not None:
    i, n = options.shard
    ids = ids[i::n]
  signature = _signature(cfg)
  engine = None
  lines = []
  if stage != "evaluate":
    start = perf_counter()
    engine = create_sequence_backend(
      "tsicl",
      device=options.device or cfg.device,
      model_path=cfg.model_path,
      batch_size=cfg.batch_size,
      allow_auto_download=False,
    )
    lines.append(f"TS-ICL load {perf_counter() - start:.3f}s")
  scores: list[pd.DataFrame] = []
  margins: list[pd.DataFrame] = []
  for panel in load_panels(cfg, ids):
    for split, mask in (("train", panel.train), ("test", panel.test)):
      n = panel.available[mask].sum(1)
      shifted = panel.shifted[mask].any(1)
      lines.append(
        f"station {panel.station} {split} complete {(n == _H).sum()}, "
        f"partial {((n > 0) & (n < _H)).sum()}, empty {(n == 0).sum()}, "
        f"shifted {shifted.sum()}, +24 h {panel.available[mask, -1].sum()}"
      )
    if stage == "preflight":
      continue
    if options.out is None:
      raise ValueError(f"A3 {stage} must specify --out")
    path = station_dir(options.out, panel.station) / "a3"
    _prepare(path, panel, signature, create=stage == "margins")
    _station(
      stage, panel, cfg, engine, path, options, arms, lines, scores, margins
    )
  if stage == "evaluate":
    assert options.out is not None
    summarize(
      pd.concat(scores, ignore_index=True),
      pd.concat(margins, ignore_index=True),
      options.out / "tables",
    )
  return lines
