"""Rule-based sentence splitter.

A port of ``textshape::split_sentence`` (textshape 1.7.5, Tyler Rinker), which
the R version of syuzhet uses for ``get_sentences``.  The original patterns are
ICU regular expressions with variable-length look-behinds, so this module uses
the third-party ``regex`` package rather than the standard ``re`` module.
"""

from __future__ import annotations

from typing import List

import regex


def _abbr_class(words):
    # "mr" -> "[mM]r" (matches the abbreviation with or without a leading capital)
    return [f"[{w[0]}{w[0].upper()}]{w[1:]}" for w in words]


# Abbreviations likely to be followed by a proper noun (e.g. "Dr. Rinker"):
# never treat the period as a sentence boundary.
_ABBR_1 = _abbr_class(
    [
        # titles
        "mr", "mrs", "ms", "dr", "prof", "sen", "rep", "rev", "gov", "atty",
        "supt", "det", "rev", "col", "gen", "lt", "cmdr", "adm", "capt", "sgt",
        "cpl", "maj",
        # entities
        "dept", "univ", "uni", "assn",
        # misc
        "vs", "mt",
        # streets
        "st",
    ]
)

# Abbreviations that, when followed by a capital letter, probably end a sentence.
_ABBR_2 = _abbr_class(
    [
        # titles
        "jr", "sr",
        # entities
        "bros", "inc", "ltd", "co", "corp", "plc",
        # months
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
        "nov", "dec", "sept",
        # days
        "mon", "tue", "wed", "thu", "fri", "sat", "sun",
        # misc
        "etc", "esp", "cf", "al",
        # streets
        "ave", "bld", "blvd", "cl", "ct", "cres", "rd",
        # measurements
        "ft", "gal", "mi", "tbsp", "tsp", "yd", "qt", "sq", "pt", "lb", "lbs",
    ]
)

_PERIOD_REG = (
    r"(?:(?<=[a-z])\.\s(?=[a-z]\.))"
    r"|"
    r"(?:(?<=([ .][a-z]))\.)(?!(?:\s[A-Z]|$)|(?:\s\s))"
    r"|"
    r"(?:(?<=[A-Z])\.(?=\s??[A-Z]\.))"
    r"|"
    r"(?:(?<=[A-Z])\.(?!\s+[A-Z][A-Za-z]))"
)

_SENT_REGEX = regex.compile(
    r"((?<=\b({a1}))\.)|((?<=\b({a2}))\.(?!\s+[A-Z]))|{p}|({d})".format(
        a1="|".join(_ABBR_1),
        a2="|".join(_ABBR_2),
        p=_PERIOD_REG,
        d=r"\.(?=\d+)",
    )
)

_TEMP = "<<<TEMP>>>"

# (pattern, replacement) pairs applied in order before splitting.
_PRE_RULES = [
    (regex.compile(r"([Pp])(\.)(\s*[Ss])(\.)"), r"\g<1><<<TEMP>>>\g<3><<<TEMP>>>"),
    (_SENT_REGEX, _TEMP),
    (regex.compile(r"(\b[Nn]o)(\.)(\s+\d)"), r"\g<1><<<TEMP>>>\g<3>"),
    (regex.compile(r"(\b\d+\s+in)(\.)(\s[a-z])"), r"\g<1><<<TEMP>>>\g<3>"),
    (regex.compile(r"([?.!]+)(['])([^,])"), r"<<<SQUOTE>>>\g<1>  \g<3>"),
    (regex.compile(r'([?.!]+)(["])([^,])'), r"<<<DQUOTE>>>\g<1>  \g<3>"),
    # middle initial
    (
        regex.compile(r"(\b[A-Z][a-z]+\s[A-Z])(\.)(\s[A-Z][a-z]+\b)"),
        r"\g<1><<<TEMP>>>\g<3>",
    ),
    # two middle initials
    (
        regex.compile(r"(\b[A-Z][a-z]+\s[A-Z])(\.)(\s[A-Z])(\.)(\s[A-Z][a-z]+\b)"),
        r"\g<1><<<TEMP>>>\g<3><<<TEMP>>>\g<5>",
    ),
]

_SPLIT_REGEX = regex.compile(
    r"((?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)(\s|(?=[a-zA-Z][a-zA-Z]*\s)))"
    r"|(?<=[A-Z][a-z][.?!])\s+"
)

_DQUOTE_RESTORE = regex.compile(r"(<<<DQUOTE>>>)([?.!]+)")
_SQUOTE_RESTORE = regex.compile(r"(<<<SQUOTE>>>)([?.!]+)")

# R's trimws() only strips these four characters.
_TRIM = regex.compile(r"^[ \t\r\n]+|[ \t\r\n]+$")


def trimws(s: str) -> str:
    """Strip leading/trailing whitespace exactly as R's ``trimws()`` does."""
    return _TRIM.sub("", s)


def _split(pattern, s: str) -> List[str]:
    # Like stringi::stri_split_regex: pieces between matches, empties kept,
    # capture groups not included in the output.
    pieces = []
    last = 0
    for m in pattern.finditer(s):
        pieces.append(s[last : m.start()])
        last = m.end()
    pieces.append(s[last:])
    return pieces


def split_sentence(text: str) -> List[str]:
    """Split a single string into sentences."""
    y = trimws(text)
    for pattern, repl in _PRE_RULES:
        y = pattern.sub(repl, y)
    out = []
    for piece in _split(_SPLIT_REGEX, y):
        piece = trimws(piece).replace(_TEMP, ".")
        piece = _DQUOTE_RESTORE.sub(r'\g<2>"', piece)
        piece = _SQUOTE_RESTORE.sub(r"\g<2>'", piece)
        out.append(piece)
    return out
