# This file is part of Patsy
# Copyright (C) 2013 Nathaniel Smith <njs@pobox.com>
# See file LICENSE.txt for license information.

# Regression tests for fixed bugs (when not otherwise better covered somewhere
# else)

import sys

from patsy import (
    EvalEnvironment,
    ModelDesc,
    Origin,
    PatsyError,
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


def test_issue_18():
    n = max(600, sys.getrecursionlimit() + 100)
    cols = [f"a{i}" for i in range(n)]
    formula = "y ~ " + " + ".join(cols)
    md = ModelDesc.from_formula(formula)
    assert len(md.lhs_termlist) == 1
    assert len(md.rhs_termlist) == n + 1

    data = {col: [1.0, 2.0] for col in cols}
    data["y"] = [3.0, 4.0]
    lhs, rhs = dmatrices(formula, data)
    assert lhs.shape == (2, 1)
    assert rhs.shape == (2, n + 1)

    inter_formula = "(" + " + ".join(cols) + ") * (b0 + b1)"
    inter_md = ModelDesc.from_formula(inter_formula)
    assert len(inter_md.rhs_termlist) == 1 + 3 * n + 2
