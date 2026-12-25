"""Files the array tasks of one run share: written whole or not at all."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pandas as pd
import pytest

from npcc.experiments import _study
from npcc.experiments._study import (
  guard_manifest,
  read_table,
  replace_text,
  write_table,
)


def test_a_reader_never_sees_a_partial_manifest(tmp_path: Path) -> None:
  """A task must never read the manifest while another one is writing it.

  Array tasks share one output directory and each writes the manifest on
  start. Written in place, the file is empty between the truncation and the
  write, and a task reading it then fails to parse it (a release task died
  of ``JSONDecodeError`` 21 s in). Every read here, against a writer that
  keeps replacing the file, must parse to one of the two signatures.
  """
  guard_manifest(tmp_path, "a", study="s", resume=False)
  path = tmp_path / "manifest.json"
  done = threading.Event()
  seen: set[str] = set()
  failures: list[BaseException] = []

  def read() -> None:
    while not done.is_set():
      try:
        seen.add(json.loads(path.read_text())["signature"])
      except (OSError, ValueError, KeyError) as error:
        failures.append(error)
        return

  reader = threading.Thread(target=read)
  reader.start()
  try:
    for i in range(2000):
      guard_manifest(tmp_path, "ab"[i % 2], study="s", resume=False)
  finally:
    done.set()
    reader.join()
  assert failures == []
  assert seen <= {"a", "b"}
  assert list(tmp_path.glob("*.partial")) == []


def test_the_manifest_is_renamed_into_place(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """The manifest must reach its path by a rename, never by an in-place write.

  The threaded check above can pass by luck on a fast file system; this one
  cannot. Only :func:`os.replace` swaps a file for readers atomically.
  """
  renamed: list[Path] = []
  original = os.replace

  def spy(src: str | Path, dst: str | Path) -> None:
    renamed.append(Path(dst))
    original(src, dst)

  monkeypatch.setattr(_study.os, "replace", spy)
  guard_manifest(tmp_path, "a", study="s", resume=False)
  assert renamed == [tmp_path / "manifest.json"]
  stored = json.loads((tmp_path / "manifest.json").read_text())
  assert stored == {"signature": "a"}


def test_a_resume_under_the_same_signature_writes_nothing(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A resume must not rewrite a manifest that already holds its signature.

  Every task of a resumed array calls this on start; each write is a moment
  another task's read could race, and none of them changes the file.
  """
  guard_manifest(tmp_path, "a", study="s", resume=False)

  def refuse(path: Path, text: str) -> None:
    raise AssertionError(f"rewrote {path}")

  monkeypatch.setattr(_study, "replace_text", refuse)
  guard_manifest(tmp_path, "a", study="s", resume=True)
  with pytest.raises(ValueError, match="signature must match"):
    guard_manifest(tmp_path, "b", study="s", resume=True)


@pytest.mark.parametrize("fmt", ["parquet", "csv"])
def test_a_failed_table_write_keeps_the_old_table(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str
) -> None:
  """A write that fails partway must leave the previous table readable.

  Adding an arm rewrites a finished cell's tables while a summary may read
  them; a crash between truncation and the end of the write would leave the
  cell with a table no reader can open, and a stray temporary file beside it.
  """
  old = pd.DataFrame({"x": [1.0, 2.0]})
  write_table(old, tmp_path / "scores", fmt)
  method = "to_parquet" if fmt == "parquet" else "to_csv"

  def fail(self: pd.DataFrame, path: Path, **kwargs: object) -> None:
    Path(path).write_bytes(b"half")
    raise OSError("disk full")

  monkeypatch.setattr(pd.DataFrame, method, fail)
  with pytest.raises(OSError, match="disk full"):
    write_table(pd.DataFrame({"x": [3.0]}), tmp_path / "scores", fmt)
  monkeypatch.undo()
  pd.testing.assert_frame_equal(read_table(tmp_path / "scores", fmt), old)
  assert list(tmp_path.glob(".*")) == []


def test_replace_text_leaves_no_temporary_file(tmp_path: Path) -> None:
  """A replaced file must leave nothing beside it.

  The temporary name is drawn per write so concurrent writers do not share
  one; each must be renamed away, or the run directory fills with them.
  """
  for text in ("one", "two"):
    replace_text(tmp_path / "config.json", text)
  assert (tmp_path / "config.json").read_text() == "two"
  assert [p.name for p in tmp_path.iterdir()] == ["config.json"]


def test_a_copied_source_tree_records_its_commit_file(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A cell computed from a copied tree must record the commit it holds.

  An array task runs a copy of the source without its history, and its
  script cannot set ``NPCC_COMMIT``: without the ``COMMIT`` file the copy
  holds, every cell's commit is empty and a summary cannot tell which code
  wrote it. A commit named by the job still wins, and a tree with neither
  records nothing rather than a guess.
  """
  module = tmp_path / "src" / "npcc" / "experiments" / "_study.py"
  module.parent.mkdir(parents=True)
  module.write_text("")
  monkeypatch.delenv("NPCC_COMMIT", raising=False)
  assert _study.code_provenance(module)["npcc_commit"] is None
  (tmp_path / "COMMIT").write_text("0123abcd\n")
  assert _study.code_provenance(module) == {
    "npcc_commit": "0123abcd",
    "uncommitted": None,
  }
  monkeypatch.setenv("NPCC_COMMIT", "feedbeef")
  assert _study.code_provenance(module)["npcc_commit"] == "feedbeef"
