import numpy as np
import pint
import pytest
from uncertainties import UFloat, ufloat

from eregion.experimental.result_units import (PintQuantityType, QuantityType, quantity_type_for_hint,
                                               quantity_type_for_value)

ureg = pint.get_application_registry()
PINT = PintQuantityType()


@pytest.mark.parametrize("hint", [pint.Quantity, pint.Quantity[float], pint.Quantity[UFloat], ureg.Quantity])
def test_pint_annotations_are_quantities(hint):
    assert isinstance(quantity_type_for_hint(hint), PintQuantityType)


@pytest.mark.parametrize("hint", [float, UFloat, np.ndarray, list[float]])
def test_other_annotations_are_not_quantities(hint):
    assert quantity_type_for_hint(hint) is None


def test_values_are_matched_by_class():
    assert isinstance(quantity_type_for_value(ureg.Quantity(2.0, "s")), PintQuantityType)
    assert quantity_type_for_value(2.0) is None


@pytest.mark.parametrize("hint, magnitude", [(pint.Quantity, float), (pint.Quantity[float], float),
                                             (pint.Quantity[UFloat], UFloat)])
def test_magnitude_hint(hint, magnitude):
    assert PINT.magnitude_hint(hint) is magnitude


def test_values_are_converted_to_the_unit_asked_for():
    value = ureg.Quantity(2.0, "s")

    assert PINT.is_compatible(value, "ms")
    assert not PINT.is_compatible(value, "m")
    assert PINT.magnitude_in(value, "ms") == 2000.0
    assert PINT.magnitude(value) == 2.0


def test_uncertain_magnitudes_are_converted():
    converted = PINT.magnitude_in(ureg.Quantity(ufloat(2.0, 0.1), "s"), "ms")

    assert (converted.nominal_value, converted.std_dev) == pytest.approx((2000.0, 100.0))


def test_quantity_type_must_implement_every_method():
    class OnlyMatches(QuantityType):
        cls = object

        def matches(self, hint):
            return False

    with pytest.raises(TypeError, match="abstract methods"):
        OnlyMatches()
