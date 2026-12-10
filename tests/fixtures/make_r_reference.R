# Generate reference outputs from the R syuzhet package for parity tests.
#
# Run from the repository root on a machine with R, syuzhet, and jsonlite:
#
#   Rscript tests/fixtures/make_r_reference.R
#
# Writes tests/fixtures/r_reference.json, which tests/test_r_parity.py uses.

library(syuzhet)
library(jsonlite)

out <- list()
for (name in c("portrait", "bovary")) {
  path <- system.file("extdata", paste0(name, ".txt"), package = "syuzhet")
  text <- get_text_as_string(path)
  sents <- get_sentences(text)
  syu <- get_sentiment(sents, method = "syuzhet")
  nrc_df <- get_nrc_sentiment(sents)
  out[[name]] <- list(
    sentences = sents,
    syuzhet = syu,
    bing = get_sentiment(sents, method = "bing"),
    afinn = get_sentiment(sents, method = "afinn"),
    nrc = get_sentiment(sents, method = "nrc"),
    nrc_sentiment = as.list(nrc_df),
    dct = get_dct_transform(syu),
    dct_lps10 = get_dct_transform(syu, low_pass_size = 10, x_reverse_len = length(syu), scale_range = TRUE),
    transformed = suppressWarnings(get_transformed_values(syu)),
    percentage = unname(get_percentage_values(syu, bins = 100))
  )
}

mm <- c(
  "That's the love and the hate of it",
  "I absolutley love, love, love it.",
  "I loved the way he looked at me but I hated that he was no longer my lover",
  "I loved, hated and despised the way he looked at me and I was happy as hell that he was my white hot lover."
)
out$mixed_messages <- lapply(mm, function(s) list(
  text = s,
  neutral_removed = unname(mixed_messages(s, TRUE)),
  neutral_kept = unname(mixed_messages(s, FALSE))
))

write_json(out, "tests/fixtures/r_reference.json", digits = NA, auto_unbox = TRUE)
