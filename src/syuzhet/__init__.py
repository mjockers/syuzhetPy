"""syuzhet: extract sentiment and sentiment-derived plot arcs from text.

A Python port of the R package ``syuzhet`` by Matthew Jockers.
"""

from .lexicons import get_sentiment_dictionary
from .plot import simple_plot
from .sentiment import (
    get_nrc_sentiment,
    get_nrc_values,
    get_sent_values,
    get_sentiment,
    get_stanford_sentiment,
    mixed_messages,
)
from .text import get_sentences, get_text_as_string, get_tokens
from .transforms import (
    get_dct_transform,
    get_percentage_values,
    get_transformed_values,
    rescale,
    rescale_x_2,
)

__version__ = "1.0.7"

__all__ = [
    "get_dct_transform",
    "get_nrc_sentiment",
    "get_nrc_values",
    "get_percentage_values",
    "get_sent_values",
    "get_sentences",
    "get_sentiment",
    "get_sentiment_dictionary",
    "get_stanford_sentiment",
    "get_text_as_string",
    "get_tokens",
    "get_transformed_values",
    "mixed_messages",
    "rescale",
    "rescale_x_2",
    "simple_plot",
]


def example_text_path(name: str):
    """Path to a bundled example text: ``"portrait"``, ``"bovary"``, or ``"quijote"``."""
    from importlib import resources

    return resources.files("syuzhet") / "data" / "extdata" / f"{name}.txt"
