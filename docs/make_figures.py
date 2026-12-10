"""Regenerate the figures used in docs/syuzhet-vignette.md.

Usage::

    python docs/make_figures.py

Each figure is produced by the same code shown in the vignette.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import syuzhet as sz  # noqa: E402
from syuzhet.plot import loess_smooth  # noqa: E402

OUT = Path(__file__).parent / "images"

# Validated categorical slots 1 and 2; one color per novel throughout.
BLUE = "#257de0"  # Portrait (and single-series charts)
ORANGE = "#f47230"  # Madame Bovary
TEXT = "#191919"
MUTED = "#666666"

plt.rcParams.update(
    {
        "figure.figsize": (7, 3.6),
        "figure.dpi": 110,
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": TEXT,
        "axes.titlesize": 12,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }
)

EXAMPLE_TEXT = """I begin this story with a neutral statement.
  Basically this is a very silly test.
  You are testing the Syuzhet package using short, inane sentences.
  I am actually very happy today.
  I have finally finished writing this package.
  Tomorrow I will be very sad.
  I won't have anything left to do.
  I might get angry and decide to do something horrible.
  I might destroy the entire package and start from scratch.
  Then again, I might find it satisfying to have completed my first Python package.
  Honestly this use of the Fourier transformation is really quite elegant.
  You might even say it's beautiful!"""


def save_simple_plot(values, name, **kwargs):
    # Draw with matplotlib's default style so the figure shows exactly what
    # simple_plot() produces for a user, without this script's styling.
    with plt.style.context("default"):
        fig = sz.simple_plot(values, **kwargs)
        fig.savefig(OUT / name, dpi=90)
    plt.close(fig)
    print("wrote", name)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def line_chart(y, title, name, x=None, color=BLUE):
    fig, ax = plt.subplots()
    ax.plot(np.arange(1, len(y) + 1) if x is None else x, y, color=color)
    ax.set(title=title, xlabel="Narrative Time", ylabel="Emotional Valence")
    save(fig, name)


def main():
    OUT.mkdir(exist_ok=True)

    s_v = sz.get_sentences(EXAMPLE_TEXT)
    s_v_sentiment = sz.get_sentiment(s_v)
    poa_v = sz.get_sentences(sz.get_text_as_string(sz.example_text_path("portrait")))
    syuzhet_vector = sz.get_sentiment(poa_v)
    bovary_v = sz.get_sentences(sz.get_text_as_string(sz.example_text_path("bovary")))
    bovary_sentiment = sz.get_sentiment(bovary_v)

    # Raw trajectory of the 12-sentence example
    line_chart(s_v_sentiment, "Sentiment of the Twelve Example Sentences", "example_trajectory.png")

    # Raw values for Portrait, one vertical line per sentence
    fig, ax = plt.subplots()
    ax.vlines(np.arange(1, len(syuzhet_vector) + 1), 0, syuzhet_vector, color=BLUE, linewidth=0.5)
    ax.set(title="Sentence Sentiment in Portrait (Raw)", xlabel="Narrative Time", ylabel="Emotional Valence")
    save(fig, "portrait_raw.png")

    # Example with a 3-sentence moving average
    rolled = np.convolve(s_v_sentiment, np.ones(3) / 3, mode="valid")
    fig, ax = plt.subplots()
    x = np.arange(1, len(s_v_sentiment) + 1)
    ax.plot(x, s_v_sentiment, color=MUTED, linewidth=1.5, label="Raw")
    ax.plot(x[1:-1], rolled, color=BLUE, label="3-sentence moving average")
    ax.set(title="Example Sentences with a Moving Average", xlabel="Narrative Time", ylabel="Emotional Valence")
    ax.legend(loc="lower left")
    save(fig, "example_rolling.png")

    # Percentage-based means
    for bins in (10, 20):
        line_chart(
            sz.get_percentage_values(syuzhet_vector, bins=bins),
            f"Portrait: Mean Sentiment in {bins} Equal Chunks",
            f"percentage_{bins}.png",
            x=np.arange(1, bins + 1),
        )

    # Fourier transform (legacy)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ft_values = sz.get_transformed_values(
            syuzhet_vector, low_pass_size=3, x_reverse_len=100, padding_factor=2, scale_vals=True
        )
    line_chart(ft_values, "Portrait: Fourier-Transformed Values", "transformed_values.png")

    # DCT
    dct_values = sz.get_dct_transform(syuzhet_vector, low_pass_size=5, x_reverse_len=100, scale_range=True)
    line_chart(dct_values, "Portrait: DCT-Transformed Values", "dct_values.png")

    # simple_plot on Bovary
    save_simple_plot(bovary_sentiment, "bovary_simple_plot.png", title="Madame Bovary")

    # NRC emotion proportions
    nrc_data = sz.get_nrc_sentiment(s_v)
    emotions = nrc_data.iloc[:, :8]
    proportions = (emotions.sum() / emotions.values.sum()).sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(proportions.index, proportions.values, color=BLUE, height=0.6)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.set(title="Share of NRC Emotion Words in the Example Sentences", xlabel="Share of emotion words")
    save(fig, "nrc_emotions.png")

    # Comparing two novels with rescale_x_2
    pwdw = round(len(syuzhet_vector) * 0.1)
    poa_rolled = np.convolve(syuzhet_vector, np.ones(pwdw) / pwdw, mode="valid")
    bwdw = round(len(bovary_sentiment) * 0.1)
    bov_rolled = np.convolve(bovary_sentiment, np.ones(bwdw) / bwdw, mode="valid")
    poa_list = sz.rescale_x_2(poa_rolled)
    bov_list = sz.rescale_x_2(bov_rolled)

    def compare(px, py, bx, by, title, xlabel, name):
        fig, ax = plt.subplots()
        ax.plot(px, py, color=BLUE, label="Portrait")
        ax.plot(bx, by, color=ORANGE, label="Madame Bovary")
        ax.set(title=title, xlabel=xlabel, ylabel="Emotional Valence (scaled)")
        ax.legend(loc="lower left")
        save(fig, name)

    compare(
        poa_list["x"], poa_list["z"], bov_list["x"], bov_list["z"],
        "Moving Averages on a Shared 0-1 Time Axis", "Narrative Time", "rescale_compare.png",
    )
    poa_sample = np.arange(0, len(poa_list["x"]), round(len(poa_list["x"]) / 100))
    bov_sample = np.arange(0, len(bov_list["x"]), round(len(bov_list["x"]) / 100))
    compare(
        poa_list["x"][poa_sample], poa_list["z"][poa_sample],
        bov_list["x"][bov_sample], bov_list["z"][bov_sample],
        "Moving Averages Sampled at 101 Points", "Narrative Time (sampled)", "rescale_sampled.png",
    )

    poa_line = sz.rescale(loess_smooth(syuzhet_vector, span=0.5))
    bov_line = sz.rescale(loess_smooth(bovary_sentiment, span=0.5))
    poa_sample = np.arange(0, len(poa_line), round(len(poa_line) / 100))
    bov_sample = np.arange(0, len(bov_line), round(len(bov_line) / 100))
    compare(
        np.arange(1, len(poa_sample) + 1), poa_line[poa_sample],
        np.arange(1, len(bov_sample) + 1), bov_line[bov_sample],
        "Loess Smooths Sampled at 101 Points", "Narrative Time (sampled)", "loess_sampled.png",
    )

    # Mixed messages
    out = pd.DataFrame([sz.mixed_messages(s) for s in bovary_v])
    out["sentence"] = bovary_v
    save_simple_plot(
        out["entropy"], "entropy_simple_plot.png",
        title="Emotional Entropy in Madame Bovary", legend_pos="top",
    )
    save_simple_plot(
        out["metric_entropy"], "metric_entropy_simple_plot.png",
        title="Metric Entropy in Madame Bovary", legend_pos="bottom",
    )


if __name__ == "__main__":
    main()
