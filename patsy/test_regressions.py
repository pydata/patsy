# This file is part of Patsy
# Copyright (C) 2013 Nathaniel Smith <njs@pobox.com>
# See file LICENSE.txt for license information.

# Regression tests for fixed bugs (when not otherwise better covered somewhere
# else)

from patsy import (
    EvalEnvironment,
    EvalFactor,
    INTERCEPT,
    ModelDesc,
    Origin,
    PatsyError,
    Term,
    build_design_matrices,
    dmatrices,
    dmatrix,
)


def test_issue_11():
    # Give a sensible error message for level mismatches
    # (At some points we've failed to put an origin= on these errors)
    env = EvalEnvironment.capture()
    data = {"X": [0, 1, 2, 3], "Y": [1, 2, 3, 4]}
    formula = "C(X) + Y"
    new_data = {"X": [0, 0, 1, 2, 3, 3, 4], "Y": [1, 2, 3, 4, 5, 6, 7]}
    info = dmatrix(formula, data)
    try:
        build_design_matrices([info.design_info], new_data)
    except PatsyError as e:
        assert e.origin == Origin(formula, 0, 4)
    else:
        assert False


def test_issue_118():
    for name in ("inf", "Inf", "nan", "NaN", "infinity"):
        md = ModelDesc.from_formula(f"{name} ~ x")
        assert md.lhs_termlist == [Term([EvalFactor(name)])]
        assert md.rhs_termlist == [INTERCEPT, Term([EvalFactor("x")])]
        lhs, rhs = dmatrices(f"{name} ~ x", {name: [1.0, 2.0], "x": [3.0, 4.0]})
        assert lhs.shape == (2, 1)
        assert rhs.shape == (2, 2)
