"""Compare against outputs of the R package (see fixtures/make_r_reference.R)."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import syuzhet as sz

FIXTURE = Path(__file__).parent / "fixtures" / "r_reference.json"

pytestmark = pytest.mark.skipif(
    not FIXTURE.exists(), reason="run tests/fixtures/make_r_reference.R to generate R reference data"
)


@pytest.fixture(scope="module")
def ref():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module", params=["portrait", "bovary"])
def book(request, ref):
    name = request.param
    sents = sz.get_sentences(sz.get_text_as_string(sz.example_text_path(name)))
    return ref[name], sents


def test_sentences(book):
    r, sents = book
    assert sents == r["sentences"]


@pytest.mark.parametrize("method", ["syuzhet", "bing", "afinn", "nrc"])
def test_sentiment(book, method):
    r, _ = book
    got = sz.get_sentiment(r["sentences"], method=method)
    np.testing.assert_allclose(got, r[method], atol=1e-9)


def test_nrc_sentiment(book):
    r, _ = book
    df = sz.get_nrc_sentiment(r["sentences"])
    for col, values in r["nrc_sentiment"].items():
        np.testing.assert_array_equal(df[col].to_numpy(), values, err_msg=col)


def test_transforms(book):
    r, _ = book
    syu = np.array(r["syuzhet"])
    np.testing.assert_allclose(sz.get_dct_transform(syu), r["dct"], atol=1e-8)
    np.testing.assert_allclose(
        sz.get_dct_transform(syu, low_pass_size=10, x_reverse_len=len(syu), scale_range=True),
        r["dct_lps10"],
        atol=1e-8,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_allclose(sz.get_transformed_values(syu), r["transformed"], atol=1e-8)
    np.testing.assert_allclose(sz.get_percentage_values(syu, bins=100), r["percentage"], atol=1e-12)


def test_mixed_messages(ref):
    for case in ref["mixed_messages"]:
        for flag, key in [(True, "neutral_removed"), (False, "neutral_kept")]:
            got = sz.mixed_messages(case["text"], flag)
            np.testing.assert_allclose([got["entropy"], got["metric_entropy"]], case[key], atol=1e-12)
