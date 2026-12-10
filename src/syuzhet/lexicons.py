"""Access to the sentiment lexicons bundled with syuzhet."""

from __future__ import annotations

import functools
from importlib import resources
from typing import Dict

import pandas as pd

_FILES = {
    "syuzhet": "syuzhet.csv.gz",
    "bing": "bing.csv.gz",
    "afinn": "afinn.csv.gz",
    "nrc": "nrc.csv.gz",
}

UNSUPPORTED_LANGUAGES = frozenset(
    [
        "arabic", "bengali", "chinese_simplified", "chinese_traditional", "greek",
        "gujarati", "hebrew", "hindi", "japanese", "marathi", "persian", "russian",
        "tamil", "telugu", "thai", "ukranian", "urdu", "yiddish",
    ]
)


@functools.lru_cache(maxsize=None)
def _load(name: str) -> pd.DataFrame:
    ref = resources.files("syuzhet") / "data" / _FILES[name]
    with resources.as_file(ref) as path:
        # keep_default_na=False: lexicons contain real words like "null" and "nan".
        return pd.read_csv(path, keep_default_na=False, na_values=[], compression="gzip")


def get_sentiment_dictionary(dictionary: str = "syuzhet", language: str = "english") -> pd.DataFrame:
    """Return one of the sentiment dictionaries used by syuzhet.

    Parameters
    ----------
    dictionary : str
        One of ``"syuzhet"``, ``"bing"``, ``"afinn"``, or ``"nrc"``.
    language : str
        Language to select when ``dictionary="nrc"``. Default ``"english"``.

    Returns
    -------
    pandas.DataFrame
        Columns ``word`` and ``value`` (plus ``lang`` and ``sentiment`` for NRC).
        A copy is returned, so modifying it does not affect the package.

    Examples
    --------
    >>> get_sentiment_dictionary().head(3)
            word  value
    0    abandon  -0.75
    1  abandoned  -0.50
    2  abandoner  -0.25
    >>> get_sentiment_dictionary("bing").head(3)
          word  value
    0       a+      1
    1   abound      1
    2  abounds      1
    >>> get_sentiment_dictionary("afinn").head(3)
            word  value
    0    abandon     -2
    1  abandoned     -2
    2   abandons     -2
    >>> get_sentiment_dictionary("nrc", language="spanish").head(3)
          lang       word sentiment  value
    0  spanish       abba  positive      1
    1  spanish  capacidad  positive      1
    2  spanish     citada  positive      1
    """
    if dictionary not in _FILES:
        raise ValueError("Must be one of: 'syuzhet', 'bing', 'nrc', or 'afinn'")
    df = _load(dictionary)
    if dictionary == "nrc":
        df = df[df["lang"] == language]
    return df.reset_index(drop=True).copy()


@functools.lru_cache(maxsize=None)
def _word_values(dictionary: str) -> Dict[str, float]:
    """Map each word to the sum of its values (words may appear more than once)."""
    df = _load(dictionary)
    return df.groupby("word", sort=False)["value"].sum().to_dict()


@functools.lru_cache(maxsize=None)
def _nrc_valence(language: str, lowercase: bool) -> Dict[str, int]:
    """NRC positive/negative words for a language, scored +1/-1 and summed per word."""
    df = _load("nrc")
    df = df[(df["lang"] == language) & df["sentiment"].isin(["positive", "negative"])]
    values = df["sentiment"].map({"positive": 1, "negative": -1})
    words = df["word"].str.lower() if lowercase else df["word"]
    return values.groupby(words.values, sort=False).sum().to_dict()
