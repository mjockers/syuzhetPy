# syuzhet (Python)

[![tests](https://github.com/mjockers/syuzhetPy/actions/workflows/tests.yml/badge.svg)](https://github.com/mjockers/syuzhetPy/actions/workflows/tests.yml)

A Python port of the R package [syuzhet](https://github.com/mjockers/syuzhet):
extract sentiment and sentiment-derived plot arcs from text.

The name "Syuzhet" comes from the Russian Formalists Victor Shklovsky and
Vladimir Propp, who divided narrative into two components, the "fabula" and the
"syuzhet". The package tries to reveal the latent structure of narrative by
means of sentiment analysis.

## Install

```bash
pip install -e .            # core
pip install -e ".[plot]"    # adds matplotlib for simple_plot()
pip install -e ".[dev]"     # tests
```

## Usage

```python
import syuzhet as sz

text = sz.get_text_as_string(sz.example_text_path("portrait"))
sentences = sz.get_sentences(text)

values = sz.get_sentiment(sentences)                    # "syuzhet" method (default)
bing = sz.get_sentiment(sentences, method="bing")
afinn = sz.get_sentiment(sentences, method="afinn")
nrc = sz.get_sentiment(sentences, method="nrc", language="english")

emotions = sz.get_nrc_sentiment(sentences)              # pandas DataFrame, 10 columns

arc = sz.get_dct_transform(values, low_pass_size=5, x_reverse_len=100, scale_range=True)
chunks = sz.get_percentage_values(values, bins=10)

fig = sz.simple_plot(values)                            # matplotlib Figure
```

## Documentation

- **Vignette:** [docs/syuzhet-vignette.md](docs/syuzhet-vignette.md) walks
  through every function with the bundled novels, including plots.
- **Function reference:** every function has a docstring with parameters,
  return values, and (for most) examples: `help(sz.get_sentiment)`, or
  `sz.get_sentiment?` in IPython/Jupyter.

## Function map

The functions have the same names and arguments as in R. Return types:

| R                            | Python                                   |
|------------------------------|------------------------------------------|
| character vector             | `list[str]`                              |
| numeric vector               | `numpy.ndarray`                          |
| data.frame                   | `pandas.DataFrame`                       |
| named vector (`mixed_messages`) | `dict`                                |
| `rescale_x_2` list           | `dict` with keys `x`, `y`, `z`           |
| `get_nrc_values` 1-row tibble | `pandas.Series`                         |
| `simple_plot` (base graphics) | returns a `matplotlib.figure.Figure`    |

## Differences from the R package

- **No `cl` argument.** Lexicon lookups use hash tables, so a full novel scores
  in well under a second and the parallel cluster option was dropped.
- **`simple_plot`'s loess curve** is computed directly at every point.
  R's `loess()` interpolates between a few fitted vertices, so this curve can
  differ very slightly. The DCT and rolling-mean curves match R.
- **`get_sentiment` method names must be exact.** R accepts partial matches
  such as `"syu"` during validation and then silently returns `NULL`.
- **`get_nrc_sentiment` and the `nrc`/`bing`/`afinn` methods return integers**
  where R returns doubles. The values are the same.
- **NRC rows with no translation** (NA words) are left out of the bundled
  lexicon. They could never match a token, but
  `get_sentiment_dictionary("nrc", ...)` returns fewer rows than in R.

Behaviors kept on purpose for parity with R:

- A word contributes its lexicon value once per sentence, however often it
  appears (R uses `lexicon$word %in% tokens`).
- `fix_curly_quotes` only converts Windows-1252 quote characters (U+0091 to
  U+0094), not Unicode curly quotes.
- Sentence splitting is a port of `textshape::split_sentence`, including its
  regex rules and their known limitations.

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

`pytest` also runs the examples in the docstrings and in the vignette, so the
documented outputs can't drift out of date. After changing anything that
affects a plot, regenerate the vignette's figures with
`python docs/make_figures.py`.

`tests/test_r_parity.py` compares the port with the R package's outputs on the
bundled novels. It is skipped unless `tests/fixtures/r_reference.json` exists.
To create that file, run `Rscript tests/fixtures/make_r_reference.R` on a
machine with R, `syuzhet`, and `jsonlite`.

The lexicons in `src/syuzhet/data` were exported from the R package's
`R/sysdata.rda` with `scripts/export_lexicons.py`.

## License

GPL-3, as for the R package. See the R package's README for lexicon
citations and licenses.
