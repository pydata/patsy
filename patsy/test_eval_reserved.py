import pytest

from patsy import PatsyError, dmatrix
from patsy.eval import EvalEnvironment, EvalFactor
from patsy.origin import Origin


def test_reserved_stateful_transform_name():
    code = "center(x) + _patsy_stobj0__center__"
    origin = Origin(code, 0, len(code))
    factor = EvalFactor(code, origin=origin)
    with pytest.raises(PatsyError, match="reserved for internal use") as exc:
        factor.memorize_passes_needed({}, EvalEnvironment.capture(0))
    assert "_patsy_stobj0__center__" in str(exc.value)
    assert exc.value.origin is origin


def test_normal_stateful_transform():
    result = dmatrix("0 + center(x)", {"x": [1.0, 2.0, 3.0]})
    assert result.tolist() == [[-1.0], [0.0], [1.0]]
