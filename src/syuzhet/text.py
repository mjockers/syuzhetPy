"""Loading text and splitting it into words and sentences."""

from __future__ import annotations

import os
import re
from typing import Iterable, List, Union

from ._sentence_split import split_sentence

TextInput = Union[str, Iterable[str]]


def _as_str_list(x: TextInput, name: str = "text") -> List[str]:
    """Normalize a string or iterable of strings to a list of strings."""
    if isinstance(x, str):
        return [x]
    try:
        items = list(x)
    except TypeError:
        raise TypeError(f"{name} must be a string or an iterable of strings.") from None
    if not all(isinstance(s, str) for s in items):
        raise TypeError(f"{name} must be a string or an iterable of strings.")
    return items


def get_text_as_string(path_to_file: Union[str, os.PathLike], encoding: str = "utf-8") -> str:
    """Load a file as a single string.

    Lines are joined with a single space, as in the R function.

    Parameters
    ----------
    path_to_file : str or path-like
        Path to a text file.
    encoding : str
        File encoding. Default ``"utf-8"``.

    Returns
    -------
    str
        The text of the file.
    """
    with open(path_to_file, encoding=encoding, newline="") as f:
        content = f.read()
    # R's readLines() splits on \n, \r\n and \r and ignores a final terminator.
    lines = re.split(r"\r\n|\r|\n", content)
    if lines and lines[-1] == "":
        lines.pop()
    return " ".join(lines)


def get_tokens(text_of_file: TextInput, pattern: str = r"\W", lowercase: bool = True) -> List[str]:
    """Split text into a list of word tokens.

    Parameters
    ----------
    text_of_file : str or iterable of str
        Text to tokenize.  Tokens from all strings are concatenated.
    pattern : str
        Regular expression for token breaking. Default ``r"\\W"``.  Note that
        ``\\W`` does not split on underscores.
    lowercase : bool
        Convert tokens to lowercase. Default ``True``.

    Returns
    -------
    list of str
        Non-empty tokens.
    """
    regex = re.compile(pattern)
    tokens = []
    for s in _as_str_list(text_of_file, "text_of_file"):
        if lowercase:
            s = s.lower()
        tokens.extend(t for t in regex.split(s) if t != "")
    return tokens


# Windows-1252 curly quotes that have been decoded as latin1 (U+0091..U+0094).
_CURLY = {"\u0091": "'", "\u0092": "'", "\u0093": '"', "\u0094": '"'}
_CURLY_TABLE = str.maketrans(_CURLY)


def _replace_curly(x: str) -> str:
    return x.translate(_CURLY_TABLE)


def get_sentences(
    text_of_file: TextInput,
    fix_curly_quotes: bool = True,
    as_vector: bool = True,
) -> Union[List[str], List[List[str]]]:
    """Split text into sentences.

    Parameters
    ----------
    text_of_file : str or iterable of str
        Text to split.
    fix_curly_quotes : bool
        If ``True``, Windows-1252 curly quote characters (``\\x91``-``\\x94``)
        are converted to ASCII quotes before splitting.  As in the R package,
        Unicode curly quotes (U+2018/U+2019/U+201C/U+201D) are left alone.
    as_vector : bool
        If ``True`` (default), return one flat list of sentences.  If ``False``,
        return one list of sentences per input string.

    Returns
    -------
    list of str, or list of list of str

    Examples
    --------
    >>> get_sentences("Mr. Brown comes! He says hello. i give him coffee.")
    ['Mr. Brown comes!', 'He says hello.', 'i give him coffee.']
    """
    texts = _as_str_list(text_of_file, "text_of_file")
    if fix_curly_quotes:
        texts = [_replace_curly(t) for t in texts]
    splits = [split_sentence(t) for t in texts]
    if as_vector:
        return [s for sents in splits for s in sents]
    return splits
