import numpy as np
import pandas as pd
import pytest

import syuzhet as sz


@pytest.fixture(scope="module")
def sents():
    return sz.get_sentences(sz.get_text_as_string(sz.example_text_path("portrait")))


@pytest.mark.parametrize("method, kind", [("syuzhet", "f"), ("bing", "i"), ("afinn", "i"), ("nrc", "i")])
def test_sentiments_returned(sents, method, kind):
    v = sz.get_sentiment(sents, method=method)
    assert isinstance(v, np.ndarray)
    assert v.dtype.kind == kind
    assert len(v) == len(sents)


def _naive(sentence, lexicon, method="syuzhet"):
    """Literal translation of R: sum(lex[lex$word %in% tokens, 'value'])."""
    import re

    s = sentence.lower()
    if method == "syuzhet":
        s = s.replace("-", "")
    tokens = set(re.split(r"[^A-Za-z']+", s))
    return lexicon.loc[lexicon["word"].isin(tokens), "value"].sum()


@pytest.mark.parametrize("method", ["syuzhet", "bing", "afinn"])
def test_matches_literal_r_semantics(sents, method):
    lex = sz.get_sentiment_dictionary(method)
    sample = sents[:300]
    expected = np.array([_naive(s, lex, method) for s in sample])
    np.testing.assert_allclose(sz.get_sentiment(sample, method=method), expected, atol=1e-12)


def test_nrc_matches_literal_r_semantics(sents):
    nrc = sz.get_sentiment_dictionary("nrc")
    lex = nrc[nrc["sentiment"].isin(["positive", "negative"])].copy()
    lex.loc[lex["sentiment"] == "negative", "value"] = -1
    lex["word"] = lex["word"].str.lower()
    sample = sents[:300]
    expected = np.array([_naive(s, lex, "nrc") for s in sample])
    np.testing.assert_array_equal(sz.get_sentiment(sample, method="nrc"), expected)


def test_repeated_words_count_once():
    assert sz.get_sentiment("love love love", method="bing")[0] == sz.get_sentiment("love", method="bing")[0]


def test_duplicate_lexicon_entries_are_summed():
    # "envious" is listed in bing as both positive and negative.
    assert sz.get_sentiment("envious", method="bing")[0] == 0


def test_syuzhet_hyphens_removed():
    assert sz.get_sentiment("good-natured") == sz.get_sentiment("goodnatured")


def test_lowercase_flag():
    assert sz.get_sentiment("LOVE", method="bing")[0] == 1
    assert sz.get_sentiment("LOVE", method="bing", lowercase=False)[0] == 0


def test_custom_lexicon():
    lex = pd.DataFrame({"word": ["python", "bug"], "value": [2.0, -1.5]})
    v = sz.get_sentiment(["I like python", "A bug in python", "nothing"], method="custom", lexicon=lex)
    np.testing.assert_allclose(v, [2.0, 0.5, 0.0])
    with pytest.raises(ValueError):
        sz.get_sentiment("x", method="custom")


def test_invalid_inputs():
    with pytest.raises(ValueError, match="Invalid method"):
        sz.get_sentiment("x", method="nope")
    with pytest.raises(ValueError, match="not yet supported"):
        sz.get_sentiment("x", method="nrc", language="Russian")
    with pytest.raises(ValueError, match="path"):
        sz.get_sentiment("x", method="stanford")


def test_get_sent_values():
    assert sz.get_sent_values(["love", "hate"], method="bing") == 0
    assert sz.get_sent_values(["love"], method="afinn") == 3


def test_get_nrc_sentiment_custom_lexicon():
    my_lexicon = pd.DataFrame(
        {"word": ["love", "love", "hate", "hate"], "sentiment": ["positive", "joy", "negative", "anger"]}
    )
    s_v = sz.get_sentences("I am in love with R programming.  \n  I hate writing code in C.")
    df = sz.get_nrc_sentiment(s_v, lexicon=my_lexicon)
    assert list(df.columns) == sz.sentiment.NRC_COLUMNS
    assert df.loc[0, ["joy", "positive"]].tolist() == [1, 1]
    assert df.loc[1, ["anger", "negative"]].tolist() == [1, 1]
    assert df.values.sum() == 4


def test_get_nrc_sentiment_builtin(sents):
    df = sz.get_nrc_sentiment(sents[:50])
    assert df.shape == (50, 10)
    # positive - negative equals the nrc method of get_sentiment when the
    # lexicon has no mixed-case entries for these words
    diff = (df["positive"] - df["negative"]).to_numpy()
    np.testing.assert_array_equal(diff, sz.get_sentiment(sents[:50], method="nrc"))


def test_get_nrc_values():
    v = sz.get_nrc_values(["abandon", "xyz"])
    assert list(v.index) == sorted(v.index)
    assert len(v) == 10
    assert v["fear"] == 1 and v["joy"] == 0


def test_get_sentiment_dictionary():
    for name in ["syuzhet", "bing", "afinn"]:
        d = sz.get_sentiment_dictionary(name)
        assert {"word", "value"} <= set(d.columns)
    spanish = sz.get_sentiment_dictionary("nrc", language="spanish")
    assert set(spanish["lang"]) == {"spanish"}
    # the CSV round trip must not turn words into missing values or booleans
    english = sz.get_sentiment_dictionary("nrc")
    assert english["word"].map(type).eq(str).all()
    assert "TRUE" in set(english["word"])
    with pytest.raises(ValueError):
        sz.get_sentiment_dictionary("other")


def test_mixed_messages():
    r = sz.mixed_messages("I loved the way he looked at me and I was happy that he was my lover.")
    assert r == {"entropy": 0.0, "metric_entropy": 0.0}
    r = sz.mixed_messages("I loved the way he looked at me but I hated that he was no longer my lover")
    assert r["entropy"] == pytest.approx(0.91829583)
    assert r["metric_entropy"] == pytest.approx(0.05101644)
