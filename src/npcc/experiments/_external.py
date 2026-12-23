"""Run an external method's script, and tell its failures apart.

An external method is a script that fits a conditional copula outside this
process, run as ``Rscript <script> <arguments>`` by :func:`_run`. What a
script prints is logged: its stdout at ``INFO``, the place for a line on the
model it fitted, such as the family it selected; its stderr, where R reports
its warnings, at ``WARNING``.

A script that exits with a nonzero status raises :class:`ScriptFailedError`:
the method's own failure on that sample, which a caller may record as a
result. Output that breaks the exchange raises :class:`ExchangeError`, a
defect of the script or of its caller, and a missing interpreter a plain
:class:`RuntimeError`, a defect of the machine; neither is the method's
outcome, and a caller must stop on them. A caller may also name a status,
:data:`REFUSED_STATUS`, with which a script reports that it refused its input
or failed a check of its own; that exit raises :class:`ExchangeError` too.
"""

from __future__ import annotations

import logging
import subprocess

logger = logging.getLogger(__name__)

#: The interpreter every script runs under. A module constant, so a test can
#: point it at a Python stand-in and run the exchange without R.
RSCRIPT: str = "Rscript"

#: The stderr lines quoted in a failure message or a warning.
_TAIL_LINES = 30

#: The exit status with which a script refuses its input or reports a failed
#: check of its own, as opposed to the method failing.
REFUSED_STATUS: int = 3


class ScriptFailedError(RuntimeError):
  """A script exited with a nonzero status: the method failed on its input."""


class ExchangeError(ValueError):
  """A script's predictions, or the harness's input, break the exchange."""


def _tail(text: str) -> str:
  return "\n".join(text.strip().splitlines()[-_TAIL_LINES:])


def _run(
  command: list[str], *, name: str, refused_status: int | None = None
) -> None:
  """Run one script to completion; raise with its stderr if it fails."""
  try:
    done = subprocess.run(command, capture_output=True, text=True, check=False)
  except FileNotFoundError as exc:
    raise RuntimeError(
      f"{command[0]} must be on PATH to run {name}; it was not found"
    ) from exc
  if refused_status is not None and done.returncode == refused_status:
    raise ExchangeError(
      f"{command[1]} must accept its input and pass its own checks for "
      f"{name}; it refused with status {refused_status} and stderr:\n"
      f"{_tail(done.stderr)}"
    )
  if done.returncode != 0:
    raise ScriptFailedError(
      f"{command[1]} must exit with status 0 for {name}; got "
      f"{done.returncode}, with stdout:\n{_tail(done.stdout)}\n"
      f"and stderr:\n{_tail(done.stderr)}"
    )
  if done.stdout.strip():
    logger.info("%s: %s", name, _tail(done.stdout))
  if done.stderr.strip():
    logger.warning("%s wrote to stderr:\n%s", name, _tail(done.stderr))
