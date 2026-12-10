# Introduction to the Syuzhet Package

*Matthew Jockers*

This vignette demonstrates the basic functions of the Syuzhet package. The
package comes with four sentiment dictionaries. It also provides access to the
robust, but computationally expensive, sentiment tool developed by the NLP
group at Stanford. That method requires a local installation of Stanford
CoreNLP (see <http://nlp.stanford.edu/software/corenlp.shtml>).

The goal of this vignette is to introduce the main functions in the package, so
that you can quickly extract plot and sentiment data from your own text files.
It uses a short example passage to show the functions and the ways their
results can be returned and visualized.

The examples assume the package is imported as `sz`, along with NumPy and
pandas:

```python
>>> import numpy as np
>>> import pandas as pd
>>> import syuzhet as sz

```

Every function has detailed documentation, which you can read with
`help(sz.get_sentiment)`, or `sz.get_sentiment?` in IPython and Jupyter.

## get_sentences

You begin by parsing a text into a list of sentences with `get_sentences()`.
The sentence splitter is a port of the rule-based splitter in the R
`textshape` package, which handles common abbreviations such as "Mr." and
"Dr.", initials, and quotations. In the example that follows, a short passage
of twelve sentences is entered directly. (You could just as easily load a text
file from your hard drive with `get_text_as_string()`, described below.)

```python
>>> my_example_text = """I begin this story with a neutral statement.
...   Basically this is a very silly test.
...   You are testing the Syuzhet package using short, inane sentences.
...   I am actually very happy today.
...   I have finally finished writing this package.
...   Tomorrow I will be very sad.
...   I won't have anything left to do.
...   I might get angry and decide to do something horrible.
...   I might destroy the entire package and start from scratch.
...   Then again, I might find it satisfying to have completed my first Python package.
...   Honestly this use of the Fourier transformation is really quite elegant.
...   You might even say it's beautiful!"""
>>> s_v = sz.get_sentences(my_example_text)

```

The result is a list named `s_v` containing 12 strings, one for each sentence.
You can inspect it as you would any other Python list:

```python
>>> type(s_v)
<class 'list'>
>>> len(s_v)
12
>>> s_v[:6]
['I begin this story with a neutral statement.', 'Basically this is a very silly test.', 'You are testing the Syuzhet package using short, inane sentences.', 'I am actually very happy today.', 'I have finally finished writing this package.', 'Tomorrow I will be very sad.']

```

## get_text_as_string

`get_text_as_string()` loads a larger file as a single string, joining its
lines with spaces. The package includes three example novels:
`"portrait"` (James Joyce's *A Portrait of the Artist as a Young Man*),
`"bovary"` (Gustave Flaubert's *Madame Bovary*), and `"quijote"` (Miguel de
Cervantes's *Don Quijote*, in Spanish). `sz.example_text_path()` returns the
path to one of them. For your own files, pass a file path instead.

```python
>>> path_to_a_text_file = sz.example_text_path("portrait")
>>> joyces_portrait = sz.get_text_as_string(path_to_a_text_file)
>>> poa_v = sz.get_sentences(joyces_portrait)
>>> len(poa_v)
5348

```

## get_tokens

`get_tokens()` splits text into words instead of sentences. You can supply your
own regular expression for word boundaries. The default, `r"\W"`, splits on any
character that is not a letter, digit, or underscore. Note that it does not
split on underscores.

```python
>>> poa_word_v = sz.get_tokens(joyces_portrait, pattern=r"\W")
>>> len(poa_word_v)
85896
>>> poa_word_v[:10]
['a', 'portrait', 'of', 'the', 'artist', 'as', 'a', 'young', 'man', 'by']

```

## get_sentiment

Once you have a list of sentences or words, pass it to `get_sentiment()`, which
scores the sentiment of each one. Its main arguments are the list and a
`method`, which selects the sentiment dictionary. The default method is
`"syuzhet"`, a dictionary developed in the Nebraska Literary Lab.

Other methods are `"bing"`, `"afinn"`, `"nrc"`, `"stanford"`, and `"custom"`.
The function's documentation (`help(sz.get_sentiment)`) gives bibliographic
citations for the dictionaries.

```python
>>> syuzhet_vector = sz.get_sentiment(poa_v, method="syuzhet")

```

The result is a NumPy array of 5,348 values, one for each sentence in
*Portrait of the Artist as a Young Man*. Here are the first few:

```python
>>> syuzhet_vector[:6]
array([ 2.5 ,  0.6 ,  0.  , -0.25,  0.  ,  0.  ])

```

You could also score individual words by passing the word list from above:
`sz.get_sentiment(poa_word_v)`.

The different methods return somewhat different results, partly because each
uses a different scale.

```python
>>> bing_vector = sz.get_sentiment(poa_v, method="bing")
>>> bing_vector[:6]
array([ 1,  0, -1, -1,  0,  0])
>>> afinn_vector = sz.get_sentiment(poa_v, method="afinn")
>>> afinn_vector[:6]
array([3, 0, 0, 1, 0, 0])
>>> nrc_vector = sz.get_sentiment(poa_v, method="nrc", language="english")
>>> nrc_vector[:6]
array([ 1,  1, -1,  0,  0,  0])

```

The Stanford method needs Java and the path to your CoreNLP directory:

```python
tagger_path = "/Applications/stanford-corenlp-full-2014-01-04"
stanford_vector = sz.get_sentiment(poa_v, method="stanford", path_to_tagger=tagger_path)
```

Because the methods use different scales, it can be more useful to compare
them with `np.sign()`, which turns positive numbers into `1`, negative numbers
into `-1`, and leaves zeros as `0`. The rows below are syuzhet, bing, afinn,
and nrc:

```python
>>> np.sign(np.vstack([syuzhet_vector[:6], bing_vector[:6], afinn_vector[:6], nrc_vector[:6]]))
array([[ 1.,  1.,  0., -1.,  0.,  0.],
       [ 1.,  0., -1., -1.,  0.,  0.],
       [ 1.,  0.,  0.,  1.,  0.,  0.],
       [ 1.,  1., -1.,  0.,  0.,  0.]])

```

Once you have sentiment values, you might add them up to measure the overall
emotional valence of the text:

```python
>>> round(float(syuzhet_vector.sum()), 2)
-209.2

```

The result is negative, which may suggest that, overall, the text is kind of a
bummer. Alternatively, you can look at the mean emotional valence:

```python
>>> round(float(syuzhet_vector.mean()), 4)
-0.0391

```

The mean is slightly below zero. This and similar summary statistics give a
better sense of how the emotions in the text are distributed. pandas'
`describe()` gives a broad summary:

```python
>>> pd.Series(syuzhet_vector).describe().round(4)
count    5348.0000
mean       -0.0391
std         1.0045
min        -8.6500
25%        -0.4500
50%         0.0000
75%         0.5000
max         6.6000
dtype: float64

```

These global measures can be informative, but they say little about how the
narrative is structured, or how positive and negative sentiment is activated
across the text. So it is often useful to plot the values: the x-axis is the
passage of time from the beginning to the end of the text, and the y-axis is
the degree of positive or negative sentiment. Here is a plot of the twelve
example sentences, using [matplotlib](https://matplotlib.org):

```python
import matplotlib.pyplot as plt

s_v_sentiment = sz.get_sentiment(s_v)
plt.plot(range(1, len(s_v_sentiment) + 1), s_v_sentiment)
plt.title("Sentiment of the Twelve Example Sentences")
plt.xlabel("Narrative Time")
plt.ylabel("Emotional Valence")
plt.show()
```

![Line chart of sentiment across the twelve example sentences](images/example_trajectory.png)

With a short piece of prose like this, the plot is easy to interpret. The
story begins in neutral territory, moves slightly negative, and then enters a
stretch of neutral-to-positive language. At the sixth sentence it turns
negative, and it reaches the low point of the passage at the eighth. After two
strongly negative sentences (eight and nine), the sentiment recovers with very
positive tenth, eleventh, and twelfth sentences: a "happy ending," if you will.

```python
>>> sz.get_sentiment(s_v)
array([ 0.  , -0.25, -0.5 ,  0.75,  0.4 , -0.5 ,  0.  , -1.5 , -1.1 ,  1.  ,
        1.  ,  0.75])

```

This is useful for demonstration, but it is hardly typical of a 300-page
novel. Over three or four hundred pages, you encounter a lot of affectual
noise. Here, for example, is a plot of every sentence in Joyce's *Portrait*:

```python
plt.vlines(range(1, len(syuzhet_vector) + 1), 0, syuzhet_vector, linewidth=0.5)
```

![Raw sentiment of every sentence in Portrait, drawn as thin vertical lines](images/portrait_raw.png)

Raw data like this can be useful for some applications, but for visualization
it is generally better to remove the noise and reveal the simple shape of the
trajectory. One way is to apply a trend line. The next plot adds a three-sentence
moving average to the twelve-sentence example:

```python
rolled = np.convolve(s_v_sentiment, np.ones(3) / 3, mode="valid")
plt.plot(range(1, 13), s_v_sentiment, label="Raw")
plt.plot(range(2, 12), rolled, label="3-sentence moving average")
```

![The example sentences with a three-sentence moving average](images/example_rolling.png)

A moving average is useful, but remember that data at the edges is lost.
Still, this kind of smoothing gives a sense of a single text's emotional
trajectory.

## get_percentage_values

To compare the shape of one trajectory with another, `get_percentage_values()`
can help. It divides a text into a number of equal chunks and calculates the
mean sentiment of each. Below, the sentiment of *Portrait* is divided into 10
chunks:

```python
>>> percent_vals = sz.get_percentage_values(syuzhet_vector, bins=10)
>>> percent_vals.round(4)
array([ 0.0136,  0.018 , -0.0759, -0.0349, -0.4642, -0.144 ,  0.053 ,
        0.1458,  0.075 ,  0.0225])

```

```python
plt.plot(range(1, 11), percent_vals)
```

![Mean sentiment of Portrait in 10 equal chunks](images/percentage_10.png)

The `bins` argument controls how many chunks the text is divided into, and so
how many sentences each chunk contains:

```python
percent_vals = sz.get_percentage_values(syuzhet_vector, bins=20)
```

![Mean sentiment of Portrait in 20 equal chunks](images/percentage_20.png)

Unfortunately, when sentence values are averaged into larger chunks, extremes
of emotional valence tend to get watered down. This is especially true when the
chunks are large: a passage of 1,000 sentences is far more likely to contain a
wide range of values than a passage of 100, and the means of longer passages
tend to converge toward 0.

That is not the only problem with percentage-based normalization. Besides
dulling the emotional variance, it makes book-to-book comparison somewhat
futile. Comparing the first tenth of a very long book, such as Melville's
*Moby Dick*, with the first tenth of a novella such as Oscar Wilde's *Picture of
Dorian Gray* is not very fruitful: in one case the first tenth is 1,000
sentences, and in the other just 100.

The package provides two alternatives to percentage-based comparison. Both
combine a transformation (Fourier or discrete cosine) with a low-pass filter.

## get_transformed_values

> **Note:** `get_transformed_values()` is kept for compatibility with older
> code and issues a warning when called. Consider using `get_dct_transform()`
> instead.

`get_transformed_values()` smooths and normalizes a trajectory with a Fourier
transform and a low-pass filter. Its arguments are described in its
documentation.

```python
ft_values = sz.get_transformed_values(
    syuzhet_vector,
    low_pass_size=3,
    x_reverse_len=100,
    padding_factor=2,
    scale_vals=True,
    scale_range=False,
)
plt.plot(range(1, 101), ft_values)
```

![Portrait smoothed with a Fourier transform, 100 points](images/transformed_values.png)

## get_dct_transform

`get_dct_transform()` is similar to `get_transformed_values()`, but it uses the
simpler discrete cosine transform (DCT) in place of the fast Fourier transform.
Its main advantage is a better representation of the values at the edges of
the smoothed trajectory.

```python
>>> dct_values = sz.get_dct_transform(
...     syuzhet_vector,
...     low_pass_size=5,
...     x_reverse_len=100,
...     scale_vals=False,
...     scale_range=True,
... )
>>> len(dct_values)
100

```

```python
plt.plot(range(1, 101), dct_values)
```

![Portrait smoothed with a discrete cosine transform, 100 points](images/dct_values.png)

## simple_plot

`simple_plot()` takes a sentiment array and applies three smoothing methods: a
moving average, loess, and the DCT. It draws two stacked plots. The first shows
all three smoothers together. The second shows only the DCT line, on a
normalized time axis of 100 points. The shape of the DCT line is the same in
both. In the following example, Flaubert's *Madame Bovary* is used in place of
Joyce's *Portrait*. `simple_plot()` returns a matplotlib figure, which you can
display or save.

```python
bovary = sz.get_text_as_string(sz.example_text_path("bovary"))
bovary_v = sz.get_sentences(bovary)
bovary_sentiment = sz.get_sentiment(bovary_v)
fig = sz.simple_plot(bovary_sentiment)
fig.savefig("bovary.png")
```

![simple_plot output for Madame Bovary: three smoothers above, the DCT shape below](images/bovary_simple_plot.png)

## get_nrc_sentiment

`get_nrc_sentiment()` implements Saif Mohammad's NRC Emotion Lexicon. According
to Mohammad, "the NRC emotion lexicon is a list of words and their associations
with eight emotions (anger, fear, anticipation, trust, surprise, sadness, joy,
and disgust) and two sentiments (negative and positive)" (see
<http://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm>). The function returns
a pandas DataFrame with one row per sentence and one column for each emotion
and each sentiment. The example below uses the twelve sentences in `s_v`:

```python
>>> nrc_data = sz.get_nrc_sentiment(s_v)
>>> list(nrc_data.columns)
['anger', 'anticipation', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'trust', 'negative', 'positive']

```

The data can be used like any other DataFrame. Here we find the sentence(s)
with any "anger" and look up the corresponding text:

```python
>>> [s_v[i] for i in np.flatnonzero(nrc_data["anger"] > 0)]
['I might get angry and decide to do something horrible.']

```

Likewise, it is easy to find the sentences that the NRC lexicon rates as
joyful:

```python
>>> for i in np.flatnonzero(nrc_data["joy"] > 0):
...     print(s_v[i])
Basically this is a very silly test.
I am actually very happy today.
I have finally finished writing this package.
Honestly this use of the Fourier transformation is really quite elegant.
You might even say it's beautiful!

```

You can view all of the emotions and their values:

```python
>>> print(nrc_data.iloc[:, :8].to_string())
    anger  anticipation  disgust  fear  joy  sadness  surprise  trust
0       0             1        0     0    0        0         0      2
1       0             0        0     0    1        0         0      0
2       0             0        0     0    0        0         0      0
3       0             1        0     0    1        0         0      1
4       0             1        1     0    1        0         1      1
5       0             1        0     0    0        0         0      0
6       0             0        0     0    0        0         0      0
7       2             0        2     1    0        0         0      0
8       0             1        0     0    0        0         0      0
9       0             0        0     0    0        0         0      0
10      0             0        0     0    1        0         0      0
11      0             0        0     0    1        0         0      0

```

Or only the negative and positive valence:

```python
>>> print(nrc_data[["negative", "positive"]].to_string())
    negative  positive
0          0         1
1          1         0
2          1         0
3          0         1
4          0         1
5          0         0
6          0         0
7          2         0
8          0         0
9          0         0
10         0         1
11         0         1

```

These last two columns are the ones the `"nrc"` method of `get_sentiment()`
uses. To get a single valence value for each sentence, the negative column is
subtracted from the positive column:

```python
>>> valence = nrc_data["positive"] - nrc_data["negative"]
>>> valence.to_numpy()
array([ 1, -1, -1,  1,  1,  0,  0, -2,  0,  0,  1,  1])

```

Finally, the share of each emotion in the text can be plotted as a bar chart:

```python
emotions = nrc_data.iloc[:, :8]
proportions = (emotions.sum() / emotions.values.sum()).sort_values()
plt.barh(proportions.index, proportions.values)
```

![Horizontal bar chart of the share of each NRC emotion in the example sentences](images/nrc_emotions.png)

## rescale_x_2

`rescale_x_2()` rescales values onto normalized x and y axes, which is useful
for comparing two sentiment arcs. Suppose we want to compare the shapes
produced by applying a moving average to two different arcs. First, compute
the raw sentiment values of *Portrait of the Artist* and *Madame Bovary*:

```python
>>> poa_v = sz.get_sentences(sz.get_text_as_string(sz.example_text_path("portrait")))
>>> poa_values = sz.get_sentiment(poa_v, method="syuzhet")
>>> bovary_v = sz.get_sentences(sz.get_text_as_string(sz.example_text_path("bovary")))
>>> bovary_values = sz.get_sentiment(bovary_v)

```

Next, calculate a moving average of each, with a window one tenth the length of
the array. `np.convolve(..., mode="valid")` returns only the complete windows,
like `zoo::rollmean()` in R:

```python
>>> pwdw = round(len(poa_values) * 0.1)
>>> poa_rolled = np.convolve(poa_values, np.ones(pwdw) / pwdw, mode="valid")
>>> bwdw = round(len(bovary_values) * 0.1)
>>> bov_rolled = np.convolve(bovary_values, np.ones(bwdw) / bwdw, mode="valid")
>>> len(poa_rolled), len(bov_rolled)
(4814, 6248)

```

The two arrays have different lengths, so we use `rescale_x_2()` to put them
on the same scale. It returns a dictionary with `x` (time from 0 to 1), `y`
(values divided by their maximum), and `z` (values rescaled to -1 to 1):

```python
>>> poa_list = sz.rescale_x_2(poa_rolled)
>>> bov_list = sz.rescale_x_2(bov_rolled)

```

Now both lines can be plotted on the same graph, even though they have
different lengths:

```python
plt.plot(poa_list["x"], poa_list["z"], label="Portrait")
plt.plot(bov_list["x"], bov_list["z"], label="Madame Bovary")
plt.legend()
```

![Moving averages of Portrait and Madame Bovary on a shared 0-to-1 time axis](images/rescale_compare.png)

Both axes are now on a common scale, but the arrays still have different
lengths, so they cannot easily be compared mathematically: the time axis of
*Portrait* has 4,814 points and that of *Madame Bovary* has 6,248.

We can sample from them. The code below takes about 100 evenly spaced samples
from each, so each line is built from the same number of points:

```python
>>> poa_sample = np.arange(0, len(poa_list["x"]), round(len(poa_list["x"]) / 100))
>>> bov_sample = np.arange(0, len(bov_list["x"]), round(len(bov_list["x"]) / 100))
>>> len(poa_sample), len(bov_sample)
(101, 101)

```

```python
plt.plot(poa_list["x"][poa_sample], poa_list["z"][poa_sample], label="Portrait")
plt.plot(bov_list["x"][bov_sample], bov_list["z"][bov_sample], label="Madame Bovary")
```

![The two moving averages sampled at 101 points each](images/rescale_sampled.png)

With the same number of values in each array, we can apply a measure of
distance or similarity, such as Euclidean distance or Pearson's correlation:

```python
>>> poa_z = poa_list["z"][poa_sample]
>>> bov_z = bov_list["z"][bov_sample]
>>> round(float(np.linalg.norm(poa_z - bov_z)), 4)  # Euclidean distance
7.2237
>>> round(float(np.corrcoef(poa_z, bov_z)[0, 1]), 4)  # correlation
-0.21

```

Some users may prefer this kind of normalization and sampling to
`get_dct_transform()`, which assumes that the main flow of the sentiment
trajectory lies in the low-frequency components of the transformed signal.
Here we sampled from values smoothed with a moving average, which is a kind of
low-pass filter. You could just as easily apply the same routine to values
smoothed some other way, such as with the loess smoother that `simple_plot()`
uses. The package's loess function is `syuzhet.plot.loess_smooth()`:

```python
from syuzhet.plot import loess_smooth

poa_line = sz.rescale(loess_smooth(poa_values, span=0.5))
bov_line = sz.rescale(loess_smooth(bovary_values, span=0.5))
poa_sample = np.arange(0, len(poa_line), round(len(poa_line) / 100))
bov_sample = np.arange(0, len(bov_line), round(len(bov_line) / 100))
plt.plot(poa_line[poa_sample], label="Portrait")
plt.plot(bov_line[bov_sample], label="Madame Bovary")
```

![Loess smooths of the two novels sampled at 101 points each](images/loess_sampled.png)

## Multilingual Sentiment Lexicons

The `"nrc"` method supports many languages through Saif Mohammad's expanded
NRC lexicon. The lexicon includes sentiment values for up to 13,901 words in
each of the following languages:

Arabic, Basque, Bengali, Catalan, Chinese_simplified, Chinese_traditional,
Danish, Dutch, English, Esperanto, Finnish, French, German, Greek, Gujarati,
Hebrew, Hindi, Irish, Italian, Japanese, Latin, Marathi, Persian, Polish,
Portuguese, Romanian, Russian, Somali, Spanish, Sudanese, Swahili, Swedish,
Tamil, Telugu, Thai, Turkish, Ukranian, Urdu, Vietnamese, Welsh, Yiddish, Zulu.

At present, Syuzhet only works with languages that use Latin character sets.
This means that Arabic, Bengali, Chinese_simplified, Chinese_traditional,
Greek, Gujarati, Hebrew, Hindi, Japanese, Marathi, Persian, Russian, Tamil,
Telugu, Thai, Ukranian, Urdu, and Yiddish are not supported, even though they
are part of the expanded NRC lexicon.

The sentence splitter in `get_sentences()` is also biased toward English
syntax. Check that your language is parsed properly by `get_sentences()`; it
may be better to skip sentence splitting in favor of word tokenization with
`get_tokens()`. Here is how to use the Spanish lexicon to detect sentiment in
*Don Quijote*:

```python
>>> my_text = sz.get_text_as_string(sz.example_text_path("quijote"))
>>> char_v = sz.get_sentences(my_text)
>>> my_text_values = sz.get_sentiment(char_v, method="nrc", language="spanish")
>>> my_text_values[:10]
array([ 0, -4,  0,  3,  2,  2, -1,  2,  1,  6])

```

## Custom Sentiment Lexicons

You can also load your own sentiment lexicon. Create it as a pandas DataFrame
with at least two columns, named `word` and `value`, and use
`method="custom"`. Here is a simple example:

```python
>>> my_text = "I love when I see something beautiful.  I hate it when ugly feelings creep into my head."
>>> char_v = sz.get_sentences(my_text)
>>> custom_lexicon = pd.DataFrame(
...     {"word": ["love", "hate", "beautiful", "ugly"], "value": [1, -1, 1, -1]}
... )
>>> sz.get_sentiment(char_v, method="custom", lexicon=custom_lexicon)
array([ 2, -2])

```

`get_nrc_sentiment()` accepts a custom lexicon too, with `word` and
`sentiment` columns; see `help(sz.get_nrc_sentiment)`.

## Performance

The R package lets you pass a parallel cluster to `get_sentiment()` to speed up
large jobs. The Python version doesn't need one: lexicon lookups use hash
tables, so scoring all of *Madame Bovary* takes a few hundredths of a second.
For very large collections, you can still process texts in parallel with
Python's `concurrent.futures` or `multiprocessing`, one text per worker.

## Mixed Messages

Sometimes you want to find the parts of a text where there is emotional
ambiguity. `mixed_messages()` offers one way to identify sentences that seem to
contain contradictory language. It calculates the "emotional entropy" of a
string from the amount of conflicting valence among its words. Emotional
entropy can be thought of as a measure of unpredictability and surprise, based
on how consistent the emotional language in a string is. A string with
conflicting emotional language may be said to contain a "mixed message."

Here is an example that finds and plots the parts of *Madame Bovary* with the
highest and lowest concentration of mixed messages:

```python
>>> sample_sents = sz.get_sentences(sz.get_text_as_string(sz.example_text_path("bovary")))
>>> out = pd.DataFrame([sz.mixed_messages(s) for s in sample_sents])
>>> out["sentence"] = sample_sents
>>> list(out.columns)
['entropy', 'metric_entropy', 'sentence']

```

```python
fig = sz.simple_plot(out["entropy"], title="Emotional Entropy in Madame Bovary", legend_pos="top")
```

![simple_plot of emotional entropy across Madame Bovary](images/entropy_simple_plot.png)

The graphic suggests that the first part of the novel has the highest
concentration of emotionally ambiguous, or conflicting, language. We can also
plot the metric entropy, which normalizes entropy by sentence length:

```python
fig = sz.simple_plot(out["metric_entropy"], title="Metric Entropy in Madame Bovary", legend_pos="bottom")
```

![simple_plot of metric entropy across Madame Bovary](images/metric_entropy_simple_plot.png)

This graph tells a slightly different story. It still shows high emotional
entropy at the beginning of the novel, but it also identifies a second wave at
around the 1,700th sentence.

To look at specific sentences, sort the DataFrame. First, a few sentences with
high entropy:

```python
>>> by_entropy = out.sort_values("entropy", ascending=False, kind="stable")
>>> for _, row in by_entropy.iloc[6:10].iterrows():
...     print(f"{row.entropy:.2f}  {row.sentence[:70]}")
1.00  Lively once, expansive and affectionate, in growing older she had beco
1.00  When she had a child, it had to be sent out to nurse.
1.00  But, peaceable by nature, the lad answered only poorly to his notions.
1.00  His mother always kept him near her; she cut out cardboard for him, to

```

And a few with high metric entropy:

```python
>>> by_metric = out.sort_values("metric_entropy", ascending=False, kind="stable")
>>> for _, row in by_metric.iloc[3:7].iterrows():
...     print(f"{row.metric_entropy:.2f}  {row.sentence}")
0.25  my poor, dear lady!
0.25  This work irritated Leon.
0.25  I adore pale women!"
0.25  The food choked her.

```

To regenerate the figures in this document, run `python docs/make_figures.py`.
