# This file is part of Patsy
# Copyright (C) 2011 Nathaniel Smith <njs@pobox.com>
# See file LICENSE.txt for license information.

# Stateful transform protocol:
#   def __init__(self):
#       pass
#   def memorize_chunk(self, input_data):
#       return None
#   def memorize_finish(self):
#       return None
#   def transform(self, input_data):
#       return output_data

# BETTER WAY: always run the first row of data through the builder alone, and
# check that it gives the same output row as when running the whole block of
# data through at once. This gives us the same information, but it's robust
# against people writing their own centering functions.

# QUESTION: right now we refuse to even fit a model that contains a
# my_transform(x)-style function. Maybe we should allow it to be fit (with a
# warning), and only disallow making predictions with it? Need to revisit this
# question once it's clearer what exactly our public API will look like,
# because right now I'm not sure how to tell whether we are being called for
# fitting versus being called for prediction.

from functools import wraps
import numpy as np
from patsy.util import (
    atleast_2d_column_default,
    asarray_or_pandas,
    have_pandas,
    pandas_friendly_reshape,
    wide_dtype_for,
    widest_float,
    safe_issubdtype,
    no_pickling,
    assert_no_pickling,
)

if have_pandas:
    import pandas

# These are made available in the patsy.* namespace
__all__ = [
    "stateful_transform",
    "center",
    "standardize",
    "scale",
]


def stateful_transform(class_):
    """Create a stateful transform callable object from a class that fulfills
    the :ref:`stateful transform protocol <stateful-transform-protocol>`.
    """

    @wraps(class_)
    def stateful_transform_wrapper(*args, **kwargs):
        transform = class_()
        transform.memorize_chunk(*args, **kwargs)
        transform.memorize_finish()
        return transform.transform(*args, **kwargs)

    stateful_transform_wrapper.__patsy_stateful_transform__ = class_
    return stateful_transform_wrapper


def _wrap_like(values, x_2d):
    # Put a plain ndarray result back into a DataFrame with the same
    # index/columns as the (pandas) input, if there was one.
    if have_pandas and isinstance(x_2d, pandas.DataFrame):
        return pandas.DataFrame(values, index=x_2d.index, columns=x_2d.columns)
    return values


def _as_wide_2d(x):
    """Return (values, x_2d): x as a 2-d ndarray in the wide dtype used
    for memorizing statistics, plus the 2-d form of the original input
    (a DataFrame if x was pandas, for index/column preservation).

    Converting column-by-column matters for DataFrames with mixed
    dtypes: np.asarray(df) first squeezes everything into float64,
    which rounds large int64 values before they can be widened.
    """
    x_2d = atleast_2d_column_default(x, preserve_pandas=True)
    arr_dtype = np.asarray(x_2d).dtype
    if arr_dtype == object:
        wide_dt = widest_float
    else:
        wide_dt = wide_dtype_for(np.asarray(x_2d))
    if have_pandas and isinstance(x_2d, pandas.DataFrame):
        if x_2d.shape[1] == 0:
            values = np.empty(x_2d.shape, dtype=wide_dt)
        else:
            values = np.column_stack(
                [
                    np.asarray(x_2d.iloc[:, i], dtype=wide_dt)
                    for i in range(x_2d.shape[1])
                ]
            )
    else:
        values = np.asarray(x_2d, dtype=wide_dt)
    return values, x_2d


# class NonIncrementalStatefulTransform(object):
#     def __init__(self):
#         self._data = []
#
#     def memorize_chunk(self, input_data, *args, **kwargs):
#         self._data.append(input_data)
#         self._args = _args
#         self._kwargs = kwargs
#
#     def memorize_finish(self):
#         all_data = np.vstack(self._data)
#         args = self._args
#         kwargs = self._kwargs
#         del self._data
#         del self._args
#         del self._kwargs
#         self.memorize_all(all_data, *args, **kwargs)
#
#     def memorize_all(self, input_data, *args, **kwargs):
#         raise NotImplementedError
#
#     def transform(self, input_data, *args, **kwargs):
#         raise NotImplementedError
#
# class QuantileEstimatingTransform(NonIncrementalStatefulTransform):
#     def memorize_all(self, input_data, *args, **kwargs):


class Center(object):
    """center(x)

    A stateful transform that centers input data, i.e., subtracts the mean.

    If input has multiple columns, centers each column separately.

    Equivalent to ``standardize(x, rescale=False)``
    """

    def __init__(self):
        self._sum = None
        self._count = 0

    def memorize_chunk(self, x):
        x, _ = _as_wide_2d(x)
        self._count += x.shape[0]
        this_total = np.sum(x, 0)
        # This is to handle potentially multi-column x's:
        if self._sum is None:
            self._sum = this_total
        else:
            self._sum += this_total

    def memorize_finish(self):
        pass

    def transform(self, x):
        x = asarray_or_pandas(x)
        x_arr = np.asarray(x)
        if safe_issubdtype(x_arr.dtype, np.integer) or x_arr.dtype == object:
            dt = float
        else:
            dt = x_arr.dtype
        # Subtract in the wide dtype used to memorize the sum, and only
        # cast back afterwards. Casting the mean (or the data) to the
        # output dtype first loses the small differences between large
        # values: e.g. centering int64 values [2**62, 2**62 + 2] used to
        # give [0, 0] instead of [-1, 1].
        mean_val = self._sum / self._count
        values, x_2d = _as_wide_2d(x)
        centered = (values - mean_val).astype(dt)
        return pandas_friendly_reshape(_wrap_like(centered, x_2d), x.shape)

    __getstate__ = no_pickling


center = stateful_transform(Center)


# See:
#   http://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#On-line_algorithm
# or page 232 of Knuth vol. 3 (3rd ed.).
class Standardize(object):
    """standardize(x, center=True, rescale=True, ddof=0)

    A stateful transform that standardizes input data, i.e. it subtracts the
    mean and divides by the sample standard deviation.

    Either centering or rescaling or both can be disabled by use of keyword
    arguments. The `ddof` argument controls the delta degrees of freedom when
    computing the standard deviation (cf. :func:`numpy.std`). The default of
    ``ddof=0`` produces the maximum likelihood estimate; use ``ddof=1`` if you
    prefer the square root of the unbiased estimate of the variance.

    If input has multiple columns, standardizes each column separately.

    .. note:: This function computes the mean and standard deviation using a
       memory-efficient online algorithm, making it suitable for use with
       large incrementally processed data-sets.
    """

    def __init__(self):
        self.current_n = 0
        self.current_mean = None
        self.current_M2 = None

    def memorize_chunk(self, x, center=True, rescale=True, ddof=0):
        x, _ = _as_wide_2d(x)
        if self.current_mean is None:
            self.current_mean = np.zeros(x.shape[1], dtype=x.dtype)
            self.current_M2 = np.zeros(x.shape[1], dtype=x.dtype)
        # XX this can surely be vectorized but I am feeling lazy:
        for i in range(x.shape[0]):
            self.current_n += 1
            delta = x[i, :] - self.current_mean
            self.current_mean += delta / self.current_n
            self.current_M2 += delta * (x[i, :] - self.current_mean)

    def memorize_finish(self):
        pass

    def transform(self, x, center=True, rescale=True, ddof=0):
        # XX: this forces all inputs to double-precision real, even if the
        # input is single- or extended-precision or complex. But I got all
        # tangled up in knots trying to do that without breaking something
        # else (e.g. by requiring an extra copy).
        # The arithmetic itself is done in the wide dtype used to memorize
        # the mean/variance, and only cast to double afterwards: casting
        # the data to double first loses the small differences between
        # large values, e.g. standardizing int64 [2**62, 2**62 + 2] used
        # to give [-1, -1] instead of [-1, 1].
        values, x_2d = _as_wide_2d(x)
        if center:
            values = values - self.current_mean
        if rescale:
            values = values / np.sqrt(self.current_M2 / (self.current_n - ddof))
        values = values.astype(float)
        return pandas_friendly_reshape(_wrap_like(values, x_2d), np.shape(x))

    __getstate__ = no_pickling


standardize = stateful_transform(Standardize)
# R compatibility:
scale = standardize
