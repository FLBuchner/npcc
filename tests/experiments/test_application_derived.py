"""The derived responses and the physical checks on the weather draws."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from npcc.experiments.application.derived import (
  DEW_POINT,
  MAGNUS,
  METEOSWISS,
  MIXING_RATIO,
  PRESSURE,
  RELATIVE_HUMIDITY,
  SONNTAG_1990,
  TEMPERATURE,
  Derivation,
  derive,
  dew_point,
  mixing_ratio,
  physical_violations,
  residuals,
  saturation_vapor_pressure,
  vapor_pressure,
)

_MODELED = (TEMPERATURE, RELATIVE_HUMIDITY, PRESSURE)
_DERIVED = (DEW_POINT, MIXING_RATIO)
_FIVE = (TEMPERATURE, DEW_POINT, RELATIVE_HUMIDITY, PRESSURE, MIXING_RATIO)


def test_meteoswiss_magnus_gives_the_hand_values_on_both_sides_of_zero() -> (
  None
):
  """A wrong constant or branch would derive another Td from every draw.

  By hand: ``6.107 exp(173.68 / 248.83) = 12.2733`` hPa at 10 C,
  ``6.108 exp(-178.56 / 235.52) = 2.86179`` hPa at -10 C, and 6.107 at 0.
  """
  np.testing.assert_allclose(
    saturation_vapor_pressure(np.array([10.0, -10.0, 0.0])),
    [12.2733, 2.86179, 6.107],
    rtol=2e-5,
  )
  np.testing.assert_allclose(
    SONNTAG_1990.saturation_vapor_pressure(np.array([0.0, 20.0])),
    [6.112, 23.3263],
    rtol=2e-5,
  )
  assert dict(MAGNUS) == {
    "sonntag1990": SONNTAG_1990,
    "meteoswiss": METEOSWISS,
  }


@pytest.mark.parametrize("name", ["meteoswiss", "sonntag1990"])
def test_the_dew_point_inverts_the_formula_at_saturation(name: str) -> None:
  """At RH = 100 the dew point is the air temperature, on either side of 0.

  A piecewise inverse that took other constants than ``e_s(T)`` did would
  move it, by up to 0.0023 C just below 0.
  """
  formula = MAGNUS[name]
  t = np.array([-30.0, -5.0, -0.3, -0.01, -1e-6, 0.0, 1e-6, 0.3, 5.0, 35.0])
  np.testing.assert_allclose(
    formula.dew_point(formula.saturation_vapor_pressure(t), t), t, atol=1e-9
  )
  np.testing.assert_allclose(
    dew_point(t, np.full_like(t, 100.0), formula), t, atol=1e-9
  )


def test_the_dew_point_takes_the_air_temperatures_constants() -> None:
  """A dew point below 0 under air above it keeps the warm constants.

  That is how MeteoSwiss computed the data's Td. Inverting on the dew
  point's own branch instead, with the cold constants, puts it 0.0045 C
  lower at T = 2 C and RH = 60 %, and 0.027 C lower at T = 0.5 C and
  RH = 30 %: residuals of up to 0.24 C against the stored data.

  By hand, with the warm constants throughout: ``e = 0.6 x 6.107
  exp(34.736 / 240.83) = 4.23271`` hPa, ``g = ln(e / 6.107) = -0.366593``,
  ``Td = 238.83 g / (17.368 - g) = -4.93685`` C; at T = 0.5 C and RH = 30 %,
  -15.0455 C; and at T = -2 C and RH = 60 %, with the cold constants
  throughout, -8.71923 C.
  """
  td = dew_point(np.array([2.0, 0.5, -2.0]), np.array([60.0, 30.0, 60.0]))
  np.testing.assert_allclose(td, [-4.93685, -15.0455, -8.71923], atol=1e-4)
  np.testing.assert_allclose(
    METEOSWISS.saturation_vapor_pressure(td, np.array([2.0, 0.5, -2.0])),
    vapor_pressure(np.array([2.0, 0.5, -2.0]), np.array([60.0, 30.0, 60.0])),
    rtol=1e-12,
  )
  own_branch = METEOSWISS.dew_point(
    vapor_pressure(np.array([2.0]), np.array([60.0])), td[:1]
  )
  assert float(td[0] - own_branch[0]) == pytest.approx(0.0045, abs=1e-4)


def test_the_derivation_reproduces_the_stored_dew_point() -> None:
  """MeteoSwiss's Td is the derivation of its T and RH, to float32 precision.

  A coefficient convention other than the data's leaves residuals of up to
  0.24 C where T and Td straddle 0 C; the data's leaves float32 rounding,
  about 1e-5 C. Skipped without the data.
  """
  path = Path("~/npcc-data/meteoswiss_zanetta2023/y.nc").expanduser()
  if not path.exists():
    pytest.skip(f"the MeteoSwiss data is not at {path}")
  xr = pytest.importorskip("xarray")
  with xr.open_dataset(path) as y:
    rows = slice(None, None, 97)
    t, rh, td = (
      y[name].values[rows].astype(np.float64)
      for name in (TEMPERATURE, RELATIVE_HUMIDITY, DEW_POINT)
    )
  ok = np.isfinite(t) & np.isfinite(rh) & np.isfinite(td) & (rh > 0)
  t, rh, td = t[ok], rh[ok], td[ok]
  straddle = (t >= 0) != (td >= 0)
  assert straddle.sum() > 1000
  residual = dew_point(t, rh) - td
  assert np.abs(residual).max() < 1e-4
  assert np.abs(residual[straddle]).max() < 1e-4


def test_the_mixing_ratio_gives_the_hand_value() -> None:
  """``e = 0.5 x 12.2733 = 6.13665`` hPa; ``w = 622 x 6.13665 / 893.86335``.

  That is 4.27027 g/kg at T = 10 C, RH = 50 % and p = 900 hPa.
  """
  e = vapor_pressure(np.array(10.0), np.array(50.0))
  assert float(e) == pytest.approx(6.13665, rel=2e-5)
  w = mixing_ratio(np.array(10.0), np.array(50.0), np.array(900.0))
  assert float(w) == pytest.approx(4.27027, rel=2e-5)


def test_derived_draws_follow_each_triple() -> None:
  """Every draw of (T, RH, p) gives its own Td and w; RH = 100 gives Td = T."""
  draws = np.array(
    [
      [[10.0, 100.0, 900.0], [10.0, 40.0, 905.0], [-2.0, 85.0, 1000.0]],
      [[0.2, 99.5, 950.0], [-0.2, 100.0, 950.0], [25.0, 30.0, 950.0]],
    ]
  )
  values = derive(draws, _MODELED, _DERIVED)

  assert values.shape == (2, 3, 2)
  np.testing.assert_array_equal(
    values[..., 0], dew_point(draws[..., 0], draws[..., 1])
  )
  np.testing.assert_array_equal(
    values[..., 1], mixing_ratio(draws[..., 0], draws[..., 1], draws[..., 2])
  )
  at_saturation = draws[..., 1] == 100.0
  np.testing.assert_allclose(
    values[..., 0][at_saturation], draws[..., 0][at_saturation], atol=1e-12
  )
  assert (values[..., 0] <= draws[..., 0] + 1e-12).all()
  sonntag = derive(draws, _MODELED, _DERIVED, Derivation("sonntag1990"))
  assert not np.allclose(sonntag[..., 0], values[..., 0])


def test_a_derived_response_needs_its_inputs_modeled() -> None:
  """Td without a modeled RH has nothing to be computed from."""
  draws = np.zeros((1, 2, 2))
  with pytest.raises(ValueError, match="not modeled"):
    derive(draws, (TEMPERATURE, PRESSURE), (DEW_POINT,))
  with pytest.raises(ValueError, match="derived must be drawn"):
    derive(draws, (TEMPERATURE, RELATIVE_HUMIDITY), (PRESSURE,))


def test_the_residual_check_reproduces_observed_values_to_rounding() -> None:
  """On values rounded as the data stores them, the check reports rounding.

  The observed Td and w here are the derivation's own, rounded to 0.1 and
  0.01, so its residuals are rounding errors; another formula's are not.
  """
  rng = np.random.default_rng(2)
  t = np.round(rng.uniform(-15, 30, 500), 1)
  rh = np.round(rng.uniform(20, 100, 500), 1)
  p = np.round(rng.uniform(850, 1030, 500), 1)
  values = np.column_stack([t, rh, p])
  observed = np.column_stack(
    [np.round(dew_point(t, rh), 1), np.round(mixing_ratio(t, rh, p), 2)]
  )

  found = residuals(values, _MODELED, _DERIVED, observed)
  assert found[DEW_POINT]["max_abs"] <= 0.05 + 1e-9
  assert found[MIXING_RATIO]["max_abs"] <= 0.005 + 1e-9
  assert 0 < found[DEW_POINT]["sd"] < 0.035
  assert found[DEW_POINT]["n"] == 500
  wrong = residuals(
    values, _MODELED, _DERIVED, observed, Derivation("sonntag1990")
  )
  assert wrong[DEW_POINT]["max_abs"] > 0.05


def test_each_check_counts_the_draws_that_break_it() -> None:
  """A miscounted check would certify impossible draws as physical.

  Case 0's draws are physical; case 1's break one bound each, the last
  only its vapor pressure: at Td = 30 C, ``e_s = 6.107 exp(521.04 /
  268.83) = 42.42`` hPa, above p = 40 hPa.
  """
  good = [10.0, 5.0, 70.9, 950.0, 5.8]
  draws = np.array(
    [
      [good, good, good, good],
      [
        [10.0, 12.0, 113.7, 950.0, 9.4],
        [10.0, 5.0, -1.0, 950.0, 5.8],
        [10.0, 5.0, 70.9, 950.0, -0.1],
        [35.0, 30.0, 75.0, 40.0, 5.8],
      ],
    ]
  )
  found = physical_violations(draws, _FIVE)

  assert METEOSWISS.saturation_vapor_pressure(
    np.array(30.0), np.array(35.0)
  ) == pytest.approx(42.42, abs=0.01)
  np.testing.assert_array_equal(found["td_above_t"], [0, 1])
  np.testing.assert_array_equal(found["rh_outside_0_100"], [0, 2])
  np.testing.assert_array_equal(found["w_negative"], [0, 1])
  np.testing.assert_array_equal(found["p_not_above_e"], [0, 1])
  np.testing.assert_array_equal(found["any"], [0, 4])


def test_a_check_without_its_responses_is_left_out() -> None:
  """A check run on missing responses would count nothing and read as zero."""
  draws = np.zeros((2, 3, 2))
  assert physical_violations(draws, (TEMPERATURE, PRESSURE)) == {}
  found = physical_violations(draws, (TEMPERATURE, MIXING_RATIO))
  assert set(found) == {"w_negative", "any"}
