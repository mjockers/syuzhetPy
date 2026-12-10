"""Smoothing, normalization, and rescaling of sentiment trajectories."""

from __future__ import annotations

import warnings
from typing import Dict, Sequence, Union

import numpy as np
from scipy import fft as sp_fft

ArrayLike = Union[Sequence[float], np.ndarray]


def _numeric(x: ArrayLike, name: str = "raw_values") -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 1 or not (np.issubdtype(arr.dtype, np.number) and not np.issubdtype(arr.dtype, np.complexfloating)):
        raise TypeError(f"{name} must be a one-dimensional numeric vector.")
    return arr.astype(float)


def _scale(x: np.ndarray) -> np.ndarray:
    """Center and scale by the sample standard deviation, like R's scale()."""
    return (x - x.mean()) / x.std(ddof=1)


def _finish(values: np.ndarray, scale_vals: bool, scale_range: bool) -> np.ndarray:
    if scale_vals and scale_range:
        raise ValueError("scale_vals and scale_range cannot both be true.")
    if scale_vals:
        return _scale(values)
    if scale_range:
        return rescale(values)
    return values


def rescale(x: ArrayLike) -> np.ndarray:
    """Rescale values linearly to the range -1 to 1.

    The smallest value becomes -1, the largest becomes 1, and the rest are
    spaced proportionally in between.

    Parameters
    ----------
    x : array-like
        Numeric values.

    Returns
    -------
    numpy.ndarray
        The rescaled values.

    Examples
    --------
    >>> rescale([2, 4, 10])
    array([-1. , -0.5,  1. ])
    """
    x = _numeric(x, "x")
    return 2 * (x - x.min()) / (x.max() - x.min()) - 1


def rescale_x_2(v: ArrayLike) -> Dict[str, np.ndarray]:
    """Rescale values on both axes, for plotting and comparing plots.

    The x values put sentiment arcs of different lengths on the same 0-to-1
    time axis, so they can be drawn on one graph.  See the vignette for a worked
    comparison of two novels.

    Parameters
    ----------
    v : array-like
        Numeric values, e.g. a smoothed sentiment arc.

    Returns
    -------
    dict
        ``x``: values from 1/n to 1, one per input value.
        ``y``: the input divided by its maximum.
        ``z``: the input rescaled to -1 to 1.

    Examples
    --------
    >>> r = rescale_x_2([1, 2, 4])
    >>> r["x"].round(4)
    array([0.3333, 0.6667, 1.    ])
    >>> r["y"]
    array([0.25, 0.5 , 1.  ])
    >>> r["z"].round(4)
    array([-1.    , -0.3333,  1.    ])
    """
    v = _numeric(v, "v")
    n = len(v)
    return {
        "x": np.arange(1, n + 1) / n,
        "y": v / v.max(),
        "z": 2 * (v - v.min()) / (v.max() - v.min()) - 1,
    }


def get_dct_transform(
    raw_values: ArrayLike,
    low_pass_size: int = 5,
    x_reverse_len: int = 100,
    scale_vals: bool = False,
    scale_range: bool = False,
) -> np.ndarray:
    """Smooth and resample values with a discrete cosine transform.

    The values are transformed with a DCT, only the lowest ``low_pass_size``
    components are kept, and the inverse transform is computed at
    ``x_reverse_len`` points.  This gives a standardized trajectory that is
    easy to plot and to compare across texts.

    Parameters
    ----------
    raw_values : array-like
        Raw sentiment values, e.g. one per sentence.
    low_pass_size : int
        Number of low-frequency components to keep. Default 5.
    x_reverse_len : int
        Number of values to return. Default 100.
    scale_vals : bool
        Standardize the output (subtract the mean, divide by the standard
        deviation). Default ``False``.
    scale_range : bool
        Rescale the output to -1 to 1. Default ``False``.

    Returns
    -------
    numpy.ndarray
        The transformed values.

    Notes
    -----
    Uses the same (unnormalized) DCT-II and inverse as R's ``dtt::dct``.

    Examples
    --------
    >>> from syuzhet import get_sentences, get_sentiment
    >>> s_v = get_sentences(
    ...     "I begin this story with a neutral statement. "
    ...     "Now I add a statement about how much I despise cats. "
    ...     "I am allergic to them. I hate them. "
    ...     "Basically this is a very silly test. But I do love dogs!"
    ... )
    >>> raw_values = get_sentiment(s_v, method="syuzhet")
    >>> raw_values
    array([ 0.  , -0.75, -0.5 , -0.75, -0.25,  0.75])
    >>> dct_vals = get_dct_transform(raw_values)
    >>> len(dct_vals)
    100
    >>> dct_vals[:3].round(4)
    array([0.0073, 0.007 , 0.0064])

    To plot the result (requires matplotlib):

    >>> import matplotlib.pyplot as plt  # doctest: +SKIP
    >>> plt.plot(dct_vals); plt.ylim(-0.1, 0.1); plt.show()  # doctest: +SKIP
    """
    x = _numeric(raw_values)
    if low_pass_size > len(x):
        raise ValueError(
            "low_pass_size must be less than or equal to the length of raw_values input vector"
        )
    if low_pass_size > x_reverse_len:
        raise ValueError("low_pass_size must be less than or equal to x_reverse_len")
    # dtt::dct(x, variant = 2) == scipy's type-II DCT / 2
    values_dct = sp_fft.dct(x, type=2) / 2
    padded = np.zeros(x_reverse_len)
    padded[:low_pass_size] = values_dct[:low_pass_size]
    # dtt::dct(x, inverted = TRUE) == scipy's type-III DCT / n
    dct_out = sp_fft.dct(padded, type=3) / x_reverse_len
    return _finish(dct_out, scale_vals, scale_range)


def get_transformed_values(
    raw_values: ArrayLike,
    low_pass_size: int = 2,
    x_reverse_len: int = 100,
    padding_factor: int = 2,
    scale_vals: bool = False,
    scale_range: bool = False,
) -> np.ndarray:
    """Smooth values with a Fourier transform (legacy).

    Kept for compatibility. Use :func:`get_dct_transform` instead.

    Parameters
    ----------
    raw_values : array-like
        Raw sentiment values, e.g. one per sentence.
    low_pass_size : int
        Number of components to keep in the low-pass filter. Default 2.
    x_reverse_len : int
        Number of values to return. Default 100.
    padding_factor : int
        Amount of zero padding, as a multiple of ``len(raw_values)``.
        Default 2.
    scale_vals : bool
        Standardize the output. Default ``False``.
    scale_range : bool
        Rescale the output to -1 to 1. Default ``False``.

    Returns
    -------
    numpy.ndarray
        The transformed values.

    Warns
    -----
    UserWarning
        Always, to point users to :func:`get_dct_transform`.

    Examples
    --------
    >>> import warnings
    >>> from syuzhet import get_sentences, get_sentiment
    >>> s_v = get_sentences(
    ...     "I begin this story with a neutral statement. "
    ...     "Now I add a statement about how much I despise cats. "
    ...     "I am allergic to them. "
    ...     "Basically this is a very silly test."
    ... )
    >>> raw_values = get_sentiment(s_v, method="bing")
    >>> raw_values
    array([ 0, -1, -1, -1])
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore")
    ...     values = get_transformed_values(raw_values)
    >>> values[:3].round(4)
    array([-1.    , -1.3858, -1.788 ])
    """
    warnings.warn(
        "This function is maintained for legacy purposes.  Consider using get_dct_transform() instead.",
        stacklevel=2,
    )
    x = _numeric(raw_values)
    if low_pass_size > len(x):
        raise ValueError(
            "low_pass_size must be less than or equal to the length of raw_values input vector"
        )
    padded = np.concatenate([x, np.zeros(len(x) * padding_factor)])
    values_fft = np.fft.fft(padded)
    lps = low_pass_size * (1 + padding_factor)
    keepers = values_fft[:lps]
    n_zeros = x_reverse_len * (1 + padding_factor) - 2 * lps + 1
    if n_zeros < 0:
        raise ValueError("x_reverse_len is too small for this low_pass_size.")
    modified_spectrum = np.concatenate(
        [keepers, np.zeros(n_zeros), np.conj(keepers[1:])[::-1]]
    )
    # R's fft(inverse = TRUE) is unnormalized; numpy's ifft divides by n.
    inverse_values = np.fft.ifft(modified_spectrum) * len(modified_spectrum)
    transformed = inverse_values[:x_reverse_len].real
    return _finish(transformed, scale_vals, scale_range)


def get_percentage_values(raw_values: ArrayLike, bins: int = 100) -> np.ndarray:
    """Split values into ``bins`` equal-width chunks and return each chunk's mean.

    Parameters
    ----------
    raw_values : array-like
        Raw sentiment values.
    bins : int
        Number of chunks. Default 100.

    Returns
    -------
    numpy.ndarray
        The mean of each chunk.
    """
    x = _numeric(raw_values)
    if not isinstance(bins, (int, np.integer)) or isinstance(bins, bool):
        raise TypeError("bins must be an integer")
    n = len(x)
    if n / bins < 2:
        raise ValueError(
            "Input vector needs to be twice as long as value number to make "
            "percentage based segmentation viable"
        )
    # Replicates R's cut(1:n, bins): equal-width, right-closed intervals whose
    # outer edges are widened by 0.1% of the range.
    lo, hi = 1.0, float(n)
    dx = hi - lo
    by = dx / bins
    breaks = lo + np.arange(bins + 1) * by
    breaks[0] = lo - dx / 1000
    breaks[-1] = hi + dx / 1000
    positions = np.arange(1, n + 1, dtype=float)
    codes = np.searchsorted(breaks, positions, side="left") - 1
    sums = np.bincount(codes, weights=x, minlength=bins)
    counts = np.bincount(codes, minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sums / counts
