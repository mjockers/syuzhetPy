"""Plotting helpers (requires matplotlib: ``pip install syuzhet[plot]``)."""

from __future__ import annotations

import numpy as np

from .transforms import ArrayLike, _numeric, get_dct_transform, rescale

# Headroom so curves that reach -1 or 1 do not touch the axes frame.
_Y_LIMIT = 1.1

_LEGEND_POS = {
    "top": "upper center",
    "bottom": "lower center",
    "left": "center left",
    "right": "center right",
    "topleft": "upper left",
    "topright": "upper right",
    "bottomleft": "lower left",
    "bottomright": "lower right",
    "center": "center",
}


def rolling_mean(x: ArrayLike, k: int, fill: float = 0.0) -> np.ndarray:
    """Centered rolling mean, same length as ``x``; incomplete windows get ``fill``.

    Equivalent to ``zoo::rollmean(x, k, fill = fill)`` in R.  For even ``k``
    the window extends one value further to the right than to the left.
    """
    x = _numeric(x, "x")
    n = len(x)
    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and len(x)")
    means = np.convolve(x, np.ones(k) / k, mode="valid")
    lead = (k - 1) // 2
    out = np.full(n, fill, dtype=float)
    out[lead : lead + len(means)] = means
    return out


def loess_smooth(y: ArrayLike, span: float = 0.5, degree: int = 2) -> np.ndarray:
    """Fitted values of a local polynomial regression of ``y`` on ``1..n``.

    Uses tricube weights over the nearest ``floor(n * span)`` points, like R's
    ``loess(y ~ x, span = span)``.  R evaluates the fit exactly only at a few
    vertices and interpolates between them, while this function computes the
    fit directly at every point, so results differ slightly.
    """
    y = _numeric(y, "y")
    n = len(y)
    x = np.arange(1, n + 1, dtype=float)
    q = int(np.floor(n * span))
    if q < degree + 1:
        raise ValueError("span is too small for the number of observations")
    q = min(q, n)
    fitted = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - q), min(n, i + q + 1)
        xs, ys = x[lo:hi], y[lo:hi]
        d = np.abs(xs - x[i])
        order = np.sort(d)
        # Bandwidth halfway between the q-th and (q+1)-th nearest distances.
        h = order[q - 1] if q >= len(order) else (order[q - 1] + order[q]) / 2
        if span > 1:
            h *= span
        h = max(h, 1e-12)
        w = np.clip(1 - (d / h) ** 3, 0, None) ** 3
        X = np.vander(xs - x[i], degree + 1, increasing=True)
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(X * sw[:, None], ys * sw, rcond=None)
        fitted[i] = coef[0]
    return fitted


def simple_plot(
    raw_values: ArrayLike,
    title: str = "Syuzhet Plot",
    legend_pos: str = "top",
    lps: int = 10,
    window: float = 0.1,
):
    """Plot three smoothings of a sentiment trajectory.

    The top panel overlays a loess smooth, a rolling mean, and a DCT smooth.
    The bottom panel shows a simplified DCT shape (5 components) on a
    normalized time axis of 100 points.

    Parameters
    ----------
    raw_values : array-like
        Raw sentiment values, e.g. one per sentence.
    title : str
        Title of the top panel.
    legend_pos : str
        Legend position: an R-style keyword (``"top"``, ``"bottomright"``, ...)
        or any matplotlib ``loc`` string.
    lps : int
        Number of low-frequency DCT components to keep. Default 10.
    window : float
        Rolling-mean window, as a fraction of the number of values.
        Default 0.1.

    Returns
    -------
    matplotlib.figure.Figure
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "simple_plot requires matplotlib; install it with `pip install syuzhet[plot]`."
        ) from e

    raw = _numeric(raw_values)
    n = len(raw)
    wdw = int(round(n * window))
    rolled = rescale(rolling_mean(raw, wdw, fill=0.0))
    half = int(round(wdw / 2))
    rolled[:half] = np.nan
    rolled[max(n - half - 1, 0) :] = np.nan
    trans = get_dct_transform(raw, low_pass_size=lps, x_reverse_len=n, scale_range=True)
    low_line = rescale(loess_smooth(raw, span=0.5))
    normed_trans = get_dct_transform(raw, scale_range=True, low_pass_size=5)

    x = np.arange(1, n + 1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))
    ax1.plot(x, low_line, color="blue", linestyle="--", label="Loess Smooth")
    ax1.plot(x, rolled, color="grey", linestyle="--", label="Rolling Mean")
    ax1.plot(x, trans, color="red", label="Syuzhet DCT")
    ax1.axhline(0, linestyle=":", color="black", linewidth=0.8)
    ax1.set_ylim(-_Y_LIMIT, _Y_LIMIT)
    ax1.set_title(title)
    ax1.set_xlabel("Full Narrative Time")
    ax1.set_ylabel("Scaled Sentiment")
    ax1.legend(loc=_LEGEND_POS.get(legend_pos, legend_pos), frameon=False, fontsize="small")

    ax2.plot(np.arange(1, len(normed_trans) + 1), normed_trans, color="red")
    ax2.set_ylim(-_Y_LIMIT, _Y_LIMIT)
    ax2.set_title("Simplified Macro Shape")
    ax2.set_xlabel("Normalized Narrative Time")
    ax2.set_ylabel("Scaled Sentiment")
    fig.tight_layout()
    return fig
