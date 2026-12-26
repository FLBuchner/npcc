"""Tests for the backend registry: names, construction and kwarg validation."""

from __future__ import annotations

import importlib
import sys

import pytest

from npcc.core import (
  ConditionalMargin,
  FitControlsRosenblattBicop,
  InvalidBackendKwargsError,
  MissingBackendDependencyError,
  QuantileTableConfig,
  RosenblattBicop,
  UnknownBackendError,
  available_backends,
  create_backend,
  documented_n_range,
  register_backend,
  validate_backend_kwargs,
)
from npcc.core.registry import _BUILTIN_TARGETS, backend_spec
from tests.conftest import NormalQuantileBackend, hermetic_backend

_BUILTINS = (
  "nori",
  "tabicl",
  "tabpfn-quantiles",
  "timesfm",
  "timestral",
  "tsicl",
)


def create(name: str, **backend_kwargs: object) -> ConditionalMargin:
  """``create_backend`` with the common arguments at their defaults."""
  return create_backend(
    name,
    transform="logit",
    quantile_table_config=QuantileTableConfig(),
    eps=1e-6,
    device="cpu",
    batch_size=None,
    backend_kwargs=backend_kwargs,
  )


def test_every_builtin_is_registered() -> None:
  """The built-ins are registered at import, whether or not their extra is.

  A backend whose name only appears once its extra is installed could not be
  named in a study config that is checked on a machine without it.
  """
  assert set(_BUILTINS) <= set(available_backends())


def test_an_unknown_name_is_refused_with_the_known_ones() -> None:
  """A typo names what is available rather than failing with a ``KeyError``."""
  with pytest.raises(UnknownBackendError, match="Unknown backend.*Available"):
    create("does-not-exist")


def test_a_missing_extra_names_its_install_command(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """An absent optional dependency surfaces as the extra to install.

  The adapter's import is blocked to stand in for the missing package; the
  factory must turn the ``ImportError`` into a ``pip install`` hint.
  """
  monkeypatch.setitem(sys.modules, "npcc.core.backends.tabicl", None)

  with pytest.raises(
    MissingBackendDependencyError, match=r"pip install npcc\[tabicl\]"
  ):
    create("tabicl")


def test_a_registered_factory_receives_the_common_arguments() -> None:
  """A registered factory is what ``create_backend`` builds through."""
  with hermetic_backend("normal-quantile-registry"):
    margin = create("normal-quantile-registry")

  assert isinstance(margin, NormalQuantileBackend)
  assert margin.transform == "logit"


def test_an_unknown_kwarg_fails_before_the_constructor() -> None:
  """A typo fails at config-load time, not deep inside a backend's init."""
  with pytest.raises(InvalidBackendKwargsError, match="unknown backend"):
    create("tabpfn-quantiles", not_a_real_kwarg=123)


@pytest.mark.parametrize(
  ("name", "kwargs", "match"),
  [
    ("timesfm", {"context_lenght": 64}, "unknown backend"),
    ("timesfm", {"context_length": 64.5}, "context_length must be int"),
    ("timesfm", {"context_length": True}, "context_length must be int"),
    ("tabpfn-quantiles", {"model_kwargs": 5}, "model_kwargs must be dict"),
    ("nori", {"bad": object()}, "JSON"),
  ],
)
def test_backend_kwargs_are_checked_against_the_schema(
  name: str, kwargs: dict[str, object], match: str
) -> None:
  """Keys outside a backend's schema, mistyped values and non-JSON are refused.

  A ``bool`` is an ``int`` to ``isinstance``, and is refused where a number
  is wanted: ``context_length = true`` in a TOML config is a mistake, not a
  length.
  """
  with pytest.raises(InvalidBackendKwargsError, match=match):
    validate_backend_kwargs(name, kwargs)


@pytest.mark.parametrize(
  ("name", "kwargs"),
  [
    ("timesfm", {"context_length": 64, "history_columns": 2}),
    ("tabpfn-quantiles", {"model_version": "v2.5", "model_kwargs": {}}),
    ("nori", {"anything": [1, 2, 3]}),
  ],
)
def test_backend_kwargs_within_the_schema_are_accepted(
  name: str, kwargs: dict[str, object]
) -> None:
  """Within the schema a call goes through, so the checks are not too tight.

  A backend with no schema takes any JSON-shaped kwarg.
  """
  validate_backend_kwargs(name, kwargs)


def test_a_float_kwarg_takes_an_integer_but_not_a_bool() -> None:
  """An integer is a float to a schema, and a ``bool`` is not a number.

  ``rate = 1`` in a TOML config means ``1.0``; refusing it would make a config
  spell every round number with a decimal point. ``rate = true`` is a mistake
  that ``isinstance(True, int)`` would otherwise let through.
  """
  with hermetic_backend("typed-float"):
    factory = backend_spec("typed-float").factory
    register_backend("typed-float", factory, kwarg_types={"rate": float})
    validate_backend_kwargs("typed-float", {"rate": 1})
    validate_backend_kwargs("typed-float", {"rate": 0.5})
    with pytest.raises(InvalidBackendKwargsError, match="rate must be float"):
      validate_backend_kwargs("typed-float", {"rate": True})


def test_documented_n_range() -> None:
  """The documented sample-size range is reported where one is declared."""
  assert documented_n_range("tabicl") == (300, 48000)
  assert documented_n_range("nori") is None


@pytest.mark.parametrize("name", ["tsicl", "timesfm", "timestral"])
def test_sequence_capabilities(name: str) -> None:
  """A time-series model used as a tabular model would read shuffled rows."""
  spec = backend_spec(name)
  assert spec.supports_missing_history
  assert spec.requires_chronological_history
  assert spec.default_batch_size == 16


def test_backend_batch_size() -> None:
  """Pair construction must not replace a backend limit with the device default."""
  with hermetic_backend("chunked"):
    factory = backend_spec("chunked").factory
    with pytest.raises(ValueError, match="positive integer"):
      register_backend("chunked", factory, default_batch_size=0)
    register_backend("chunked", factory, default_batch_size=7)
    assert create("chunked").batch_size == 7
    for requested, expected in ((None, 7), (3, 3)):
      pair = RosenblattBicop(
        FitControlsRosenblattBicop(backend="chunked", batch_size=requested)
      )
      assert pair.batch_size == expected
      assert (
        pair.u_given_vx_.batch_size == pair.v_given_ux_.batch_size == expected
      )


@pytest.mark.parametrize("name", sorted(_BUILTIN_TARGETS))
def test_a_spec_declares_what_its_adapter_declares(name: str) -> None:
  """A built-in's spec and its adapter class agree on missing history.

  The spec is read without importing the adapter -- that is what keeps
  ``import npcc`` free of the extras -- so the two declarations are written
  twice, and a mismatch would let a caller plan a fit with gaps that the
  adapter then refuses, or drop rows the adapter would have kept. An
  adapter whose extra is not installed is skipped.
  """
  module_name, class_name = _BUILTIN_TARGETS[name].split(":")
  try:
    module = importlib.import_module(module_name)
  except ImportError as exc:
    pytest.skip(f"{name}'s adapter is not importable here: {exc}")
  adapter = getattr(module, class_name)
  assert issubclass(adapter, ConditionalMargin)
  assert (
    backend_spec(name).supports_missing_history
    == adapter.supports_missing_history
  )


def test_every_builtin_names_its_adapter() -> None:
  """Every built-in backend is covered by the declaration check above.

  A built-in registered without its adapter's path would drop out of that
  check silently.
  """
  assert sorted(_BUILTIN_TARGETS) == sorted(_BUILTINS)
