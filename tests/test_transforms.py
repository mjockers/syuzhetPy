import math
import warnings

import numpy as np
import pytest

import syuzhet as sz
from syuzhet.plot import loess_smooth, rolling_mean


def dtt_dct2(x):
    """Literal port of dtt::dct(x, variant = 2)."""
    n = len(x)
    j = np.arange(n)
    return np.array([np.sum(x * np.cos(np.pi / n * (j + 0.5) * k)) for k in range(n)])


def dtt_idct2(x):
    """Literal port of dtt::dct(x, inverted = TRUE)."""
    n = len(x)
    j = np.arange(1, n)
    res = np.array([0.5 * x[0] + np.sum(x[1:] * np.cos(np.pi / n * j * (k + 0.5))) for k in range(n)])
    return res * (2 / n)


def r_dct_transform(raw, low_pass_size=5, x_reverse_len=100):
    keepers = dtt_dct2(np.asarray(raw, float))[:low_pass_size]
    padded = np.concatenate([keepers, np.zeros(x_reverse_len - low_pass_size)])
    return dtt_idct2(padded)


@pytest.fixture(scope="module")
def raw():
    rng = np.random.default_rng(1)
    return rng.normal(size=537)


@pytest.mark.parametrize("lps, n_out", [(5, 100), (3, 50), (10, 537), (1, 20)])
def test_dct_matches_dtt(raw, lps, n_out):
    np.testing.assert_allclose(
        sz.get_dct_transform(raw, low_pass_size=lps, x_reverse_len=n_out),
        r_dct_transform(raw, lps, n_out),
        atol=1e-9,
    )


def test_dct_scaling(raw):
    r = sz.get_dct_transform(raw, scale_range=True)
    assert r.min() == pytest.approx(-1) and r.max() == pytest.approx(1)
    s = sz.get_dct_transform(raw, scale_vals=True)
    assert s.mean() == pytest.approx(0, abs=1e-12) and s.std(ddof=1) == pytest.approx(1)
    with pytest.raises(ValueError):
        sz.get_dct_transform(raw, scale_vals=True, scale_range=True)
    with pytest.raises(ValueError):
        sz.get_dct_transform(raw[:3], low_pass_size=5)
    with pytest.raises(TypeError):
        sz.get_dct_transform(["a", "b"])


def r_transformed_values(raw, low_pass_size=2, x_reverse_len=100, padding_factor=2):
    """Literal port using an explicit (unnormalized) DFT."""

    def dft(z, inverse=False):
        n = len(z)
        sign = 1 if inverse else -1
        k = np.arange(n)
        return np.array([np.sum(z * np.exp(sign * 2j * np.pi * k * m / n)) for m in range(n)])

    vals = dft(np.concatenate([raw, np.zeros(len(raw) * padding_factor)]))
    lps = low_pass_size * (1 + padding_factor)
    keepers = vals[:lps]
    spectrum = np.concatenate(
        [keepers, np.zeros(x_reverse_len * (1 + padding_factor) - 2 * lps + 1), np.conj(keepers[1:])[::-1]]
    )
    return dft(spectrum, inverse=True)[:x_reverse_len].real


def test_transformed_values_matches_r(raw):
    with pytest.warns(UserWarning, match="legacy"):
        got = sz.get_transformed_values(raw[:120])
    np.testing.assert_allclose(got, r_transformed_values(raw[:120]), atol=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sz.get_transformed_values(raw, scale_range=True)
    assert r.min() == pytest.approx(-1) and r.max() == pytest.approx(1)


def r_cut_means(x, bins):
    """Port of split(x, cut(1:n, bins)) + mean, written the long way."""
    n = len(x)
    dx = n - 1
    breaks = [1 + i * dx / bins for i in range(bins + 1)]
    breaks[0] = 1 - dx / 1000
    breaks[-1] = n + dx / 1000
    groups = [[] for _ in range(bins)]
    for pos, val in enumerate(x, start=1):
        for b in range(bins):
            if breaks[b] < pos <= breaks[b + 1]:
                groups[b].append(val)
                break
    return np.array([np.mean(g) if g else math.nan for g in groups])


@pytest.mark.parametrize("n, bins", [(537, 100), (200, 100), (1000, 10), (21, 10), (250, 7)])
def test_percentage_values_matches_cut(n, bins):
    x = np.random.default_rng(n).normal(size=n)
    np.testing.assert_allclose(sz.get_percentage_values(x, bins), r_cut_means(x, bins))


def test_percentage_values_errors():
    with pytest.raises(ValueError):
        sz.get_percentage_values(np.arange(10.0), bins=10)


def test_rescale():
    np.testing.assert_allclose(sz.rescale([0, 5, 10]), [-1, 0, 1])
    r = sz.rescale_x_2([1, 2, 4])
    np.testing.assert_allclose(r["x"], [1 / 3, 2 / 3, 1])
    np.testing.assert_allclose(r["y"], [0.25, 0.5, 1])
    np.testing.assert_allclose(r["z"], [-1, -1 / 3, 1])


def test_rolling_mean_matches_zoo():
    x = np.arange(1, 11, dtype=float)
    # zoo::rollmean(1:10, 3, fill = 0)
    np.testing.assert_allclose(rolling_mean(x, 3), [0, 2, 3, 4, 5, 6, 7, 8, 9, 0])
    # zoo::rollmean(1:10, 4, fill = 0)
    np.testing.assert_allclose(rolling_mean(x, 4), [0, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 0, 0])


def test_loess_reproduces_quadratic():
    x = np.arange(1, 51, dtype=float)
    y = 0.3 * x**2 - 2 * x + 1
    np.testing.assert_allclose(loess_smooth(y), y, rtol=1e-8)


def test_simple_plot(raw):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = sz.simple_plot(raw, title="Test")
    assert len(fig.axes) == 2
    assert fig.axes[0].get_title() == "Test"
    plt.close(fig)
