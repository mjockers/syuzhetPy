"""Sentence- and word-level sentiment scoring."""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
from collections import Counter
from typing import Dict, Iterable, List, Mapping, Optional, Union

import numpy as np
import pandas as pd

from . import lexicons
from .lexicons import UNSUPPORTED_LANGUAGES
from .text import TextInput, _as_str_list, get_tokens

METHODS = ("syuzhet", "afinn", "bing", "nrc", "stanford", "custom")

NRC_COLUMNS = [
    "anger",
    "anticipation",
    "disgust",
    "fear",
    "joy",
    "sadness",
    "surprise",
    "trust",
    "negative",
    "positive",
]

DEFAULT_REGEX = r"[^A-Za-z']+"


def _score(tokens: Iterable[str], word_values: Mapping[str, float]):
    # Each distinct lexicon word counts once per string, however often it
    # occurs -- this mirrors R's `lexicon$word %in% tokens`.
    vals = [word_values[w] for w in set(tokens) if w in word_values]
    if all(isinstance(v, (int, np.integer)) for v in vals):
        return int(sum(vals))
    return math.fsum(vals)


def _lexicon_word_values(lexicon: pd.DataFrame) -> Dict[str, float]:
    if not isinstance(lexicon, pd.DataFrame) or not {"word", "value"} <= set(lexicon.columns):
        raise ValueError("lexicon must be a pandas DataFrame with 'word' and 'value' columns.")
    return lexicon.groupby("word", sort=False)["value"].sum().to_dict()


def get_sentiment(
    char_v: TextInput,
    method: str = "syuzhet",
    path_to_tagger: Optional[str] = None,
    language: str = "english",
    lexicon: Optional[pd.DataFrame] = None,
    regex: str = DEFAULT_REGEX,
    lowercase: bool = True,
) -> np.ndarray:
    """Score the sentiment of each string in ``char_v``.

    The default ``"syuzhet"`` dictionary was developed in the Nebraska Literary
    Lab from 165,000 human-coded sentences taken from a small corpus of
    contemporary novels, so it should be better tuned to fiction than the others.

    Syuzhet only works with languages that use Latin character sets.

    Parameters
    ----------
    char_v : str or iterable of str
        Strings (usually sentences) to evaluate.
    method : str
        One of ``"syuzhet"``, ``"bing"``, ``"afinn"``, ``"nrc"``, ``"stanford"``,
        or ``"custom"``.
    path_to_tagger : str, optional
        Local path to a Stanford CoreNLP installation (``method="stanford"``).
    language : str
        Language of the NRC lexicon (``method="nrc"`` only).
    lexicon : pandas.DataFrame, optional
        A lexicon with ``word`` and ``value`` columns (``method="custom"``).
    regex : str
        Regular expression for splitting strings into words.
        Default ``r"[^A-Za-z']+"``.
    lowercase : bool
        Convert text to lowercase before scoring. Default ``True``.

    Returns
    -------
    numpy.ndarray
        One sentiment value per input string.  For ``"stanford"``, one value per
        sentence detected by CoreNLP.

    Notes
    -----
    A word contributes its lexicon value once per string, no matter how many
    times it occurs in that string.

    References
    ----------
    Bing Liu, Minqing Hu and Junsheng Cheng. "Opinion Observer: Analyzing and
    Comparing Opinions on the Web." WWW-2005.

    Minqing Hu and Bing Liu. "Mining and Summarizing Customer Reviews."
    KDD-2004.

    Saif Mohammad and Peter Turney. "Emotions Evoked by Common Words and
    Phrases: Using Mechanical Turk to Create an Emotion Lexicon." NAACL-HLT
    2010 Workshop on Computational Approaches to Analysis and Generation of
    Emotion in Text.

    Finn Årup Nielsen. "A new ANEW: Evaluation of a word list for sentiment
    analysis in microblogs." ESWC2011 Workshop on Making Sense of Microposts.

    Manning et al. "The Stanford CoreNLP Natural Language Processing Toolkit."
    ACL 2014 System Demonstrations.
    """
    if method not in METHODS:
        raise ValueError(f"Invalid method {method!r}; must be one of {METHODS}.")
    texts = _as_str_list(char_v, "char_v")
    language = language.lower()
    if language in UNSUPPORTED_LANGUAGES:
        raise ValueError("Sorry, your language choice is not yet supported.")
    if lowercase:
        texts = [t.lower() for t in texts]

    if method == "stanford":
        if path_to_tagger is None:
            raise ValueError(
                "You must include a path to your installation of the coreNLP package. "
                "See http://nlp.stanford.edu/software/corenlp.shtml"
            )
        return get_stanford_sentiment(texts, path_to_tagger)

    if method == "syuzhet":
        # The syuzhet lexicon removes hyphens from compound words.
        texts = [t.replace("-", "") for t in texts]

    if method in ("syuzhet", "bing", "afinn"):
        word_values = lexicons._word_values(method)
    elif method == "nrc":
        word_values = lexicons._nrc_valence(language, lowercase)
    else:  # custom
        if lexicon is None:
            raise ValueError("method='custom' requires a lexicon.")
        word_values = _lexicon_word_values(lexicon)

    splitter = re.compile(regex)
    return np.array([_score(splitter.split(t), word_values) for t in texts])


def get_sent_values(
    char_v: Union[str, Iterable[str]],
    method: str = "syuzhet",
    lexicon: Optional[pd.DataFrame] = None,
):
    """Sum the sentiment values of a collection of words.

    Parameters
    ----------
    char_v : str or iterable of str
        Words to look up.
    method : str
        ``"syuzhet"``, ``"bing"``, ``"afinn"``, ``"nrc"``, or ``"custom"``.
    lexicon : pandas.DataFrame, optional
        A lexicon with ``word`` and ``value`` columns; required for ``"nrc"``
        and ``"custom"``.

    Returns
    -------
    int or float
        The summed sentiment value.
    """
    words = _as_str_list(char_v, "char_v")
    if method == "syuzhet":
        words = [w.replace("-", "") for w in words]
    if method in ("syuzhet", "bing", "afinn"):
        word_values = lexicons._word_values(method)
    elif method in ("nrc", "custom"):
        if lexicon is None:
            raise ValueError(f"method={method!r} requires a lexicon.")
        word_values = _lexicon_word_values(lexicon)
    else:
        raise ValueError(f"Invalid method {method!r}.")
    return _score(words, word_values)


def _emotion_map(lexicon: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """word -> {sentiment: summed value}"""
    out: Dict[str, Dict[str, float]] = {}
    grouped = lexicon.groupby(["word", "sentiment"], sort=False)["value"].sum()
    for (word, sentiment), value in grouped.items():
        out.setdefault(word, {})[sentiment] = value
    return out


def _emotion_totals(words: Iterable[str], emotion_map) -> Counter:
    totals: Counter = Counter()
    for w in set(words):
        if w in emotion_map:
            totals.update(emotion_map[w])
    return totals


def get_nrc_sentiment(
    char_v: TextInput,
    language: str = "english",
    lowercase: bool = True,
    lexicon: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Score each string for the eight NRC emotions and two valences.

    Parameters
    ----------
    char_v : str or iterable of str
        Strings (usually sentences) to evaluate.
    language : str
        NRC lexicon language. Default ``"english"``.
    lowercase : bool
        Convert text to lowercase before scoring. Default ``True``.
    lexicon : pandas.DataFrame, optional
        A custom lexicon with ``word`` and ``sentiment`` columns.  Each
        ``sentiment`` must be ``"positive"``, ``"negative"``, or one of the
        emotions ``"anger"``, ``"anticipation"``, ``"disgust"``, ``"fear"``,
        ``"joy"``, ``"sadness"``, ``"surprise"``, ``"trust"``.  A word may
        appear on several rows (e.g. once as ``"fear"`` and once as
        ``"negative"``).

    Returns
    -------
    pandas.DataFrame
        One row per input string and the columns ``anger``, ``anticipation``,
        ``disgust``, ``fear``, ``joy``, ``sadness``, ``surprise``, ``trust``,
        ``negative``, ``positive``.

    References
    ----------
    Saif Mohammad and Peter Turney. "Emotions Evoked by Common Words and
    Phrases: Using Mechanical Turk to Create an Emotion Lexicon." NAACL-HLT
    2010 Workshop on Computational Approaches to Analysis and Generation of
    Emotion in Text. See http://saifmohammad.com/WebPages/lexicons.html

    Examples
    --------
    >>> import pandas as pd
    >>> from syuzhet import get_sentences
    >>> my_lexicon = pd.DataFrame({
    ...     "word": ["love", "love", "hate", "hate"],
    ...     "sentiment": ["positive", "joy", "negative", "anger"],
    ... })
    >>> s_v = get_sentences("I am in love with Python. I hate writing code in C.")
    >>> get_nrc_sentiment(s_v, lexicon=my_lexicon)[["anger", "joy", "negative", "positive"]]
       anger  joy  negative  positive
    0      0    1         0         1
    1      1    0         1         0
    """
    texts = _as_str_list(char_v, "char_v")
    if lexicon is None:
        lex = lexicons._load("nrc")
        lex = lex[lex["lang"] == language]
    else:
        if not {"word", "sentiment"} <= set(lexicon.columns):
            raise ValueError("custom lexicon must have a 'word' and a 'sentiment' column")
        lex = lexicon.assign(value=1)
    emotion_map = _emotion_map(lex)

    if lowercase:
        texts = [t.lower() for t in texts]
    splitter = re.compile(DEFAULT_REGEX)
    rows = [_emotion_totals(splitter.split(t), emotion_map) for t in texts]
    df = pd.DataFrame.from_records(rows, columns=NRC_COLUMNS)
    return df.fillna(0).astype(int)


def get_nrc_values(
    word_vector: Union[str, Iterable[str]],
    language: str = "english",
    lexicon: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """Sum NRC emotion and valence values for a collection of words.

    Parameters
    ----------
    word_vector : str or iterable of str
        Words to look up.
    language : str
        NRC lexicon language (used when ``lexicon`` is ``None``).
    lexicon : pandas.DataFrame, optional
        A lexicon with ``word``, ``sentiment``, and ``value`` columns.

    Returns
    -------
    pandas.Series
        One value per sentiment found in the lexicon, indexed by sentiment
        name in alphabetical order.
    """
    if lexicon is None:
        lex = lexicons._load("nrc")
        lexicon = lex[lex["lang"] == language]
    if not {"word", "sentiment", "value"} <= set(lexicon.columns):
        raise ValueError("custom lexicon must have a 'word', a 'sentiment' and a 'value' column")
    words = set(_as_str_list(word_vector, "word_vector"))
    matched = lexicon[lexicon["word"].isin(words)]
    totals = matched.groupby("sentiment")["value"].sum()
    all_sentiments = sorted(lexicon["sentiment"].unique())
    return totals.reindex(all_sentiments, fill_value=0).rename_axis(None)


_STANFORD_LABELS = [
    (re.compile(r".*Very positive"), "1"),
    (re.compile(r".*Very negative"), "-1"),
    (re.compile(r".*Positive"), "0.5"),
    (re.compile(r".*Neutral"), "0"),
    (re.compile(r".*Negative"), "-0.5"),
]


def get_stanford_sentiment(text_vector: TextInput, path_to_stanford_tagger: str) -> np.ndarray:
    """Score sentiment with the Stanford CoreNLP sentiment pipeline.

    Requires Java and a local CoreNLP installation.  CoreNLP detects sentence
    boundaries itself and scores each sentence separately, so the returned
    array may not be the same length as the input.

    Parameters
    ----------
    text_vector : str or iterable of str
        Text to score.
    path_to_stanford_tagger : str
        Directory where CoreNLP is installed.

    Returns
    -------
    numpy.ndarray
        Values of -1, -0.5, 0, 0.5, or 1 per detected sentence.
    """
    texts = _as_str_list(text_vector, "text_vector")
    fd, tmp_path = tempfile.mkstemp(suffix=".txt", text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(texts) + "\n")
        proc = subprocess.run(
            [
                "java", "-cp", "*", "-Xmx5g",
                "edu.stanford.nlp.sentiment.SentimentPipeline",
                "-file", tmp_path,
            ],
            cwd=path_to_stanford_tagger,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=True,
        )
    finally:
        os.remove(tmp_path)
    lines = proc.stdout.splitlines()
    values: List[float] = []
    for line in lines[1::2]:
        for pattern, repl in _STANFORD_LABELS:
            line = pattern.sub(repl, line)
        values.append(float(line))
    return np.array(values)


def mixed_messages(string: str, remove_neutral: bool = True) -> Dict[str, float]:
    """Measure the "emotional entropy" of a string.

    Emotional entropy measures the unpredictability of the emotional language
    in a string.  A string with conflicting valence may be said to express a
    "mixed message".

    Parameters
    ----------
    string : str
        A string of words.
    remove_neutral : bool
        Remove neutral words before computing entropy. Default ``True``.

    Returns
    -------
    dict
        ``{"entropy": ..., "metric_entropy": ...}``.  ``entropy`` is the Shannon
        entropy of the word valence signs; ``metric_entropy`` divides it by the
        number of tokens.

    Examples
    --------
    >>> mixed_messages("That's the love and the hate of it")
    {'entropy': 1.0, 'metric_entropy': 0.1111111111111111}
    >>> mixed_messages("I absolutley love, love, love it.")
    {'entropy': 0.0, 'metric_entropy': 0.0}
    >>> mixed_messages("I loved the way he looked at me but I hated that he was no longer my lover")
    {'entropy': 0.9182958340544896, 'metric_entropy': 0.05101643522524942}
    """
    tokens = get_tokens(string)
    sen = np.sign(get_sentiment(tokens)) if tokens else np.array([])
    if remove_neutral:
        sen = sen[sen != 0]
    if len(sen):
        _, counts = np.unique(sen, return_counts=True)
        freqs = counts / len(sen)
        entropy = float(-np.sum(freqs * np.log2(freqs))) + 0.0
    else:
        entropy = 0.0
    metric_entropy = entropy / len(tokens) if tokens else float("nan")
    return {"entropy": entropy, "metric_entropy": metric_entropy}
