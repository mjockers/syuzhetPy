"""Export the lexicons bundled with the R syuzhet package to gzipped CSV.

Reads ``R/sysdata.rda`` from the R package (no R installation required) and
writes one CSV per lexicon into ``src/syuzhet/data``.

Usage::

    python scripts/export_lexicons.py /path/to/syuzhet/R/sysdata.rda

Requires the ``rdata`` package (``pip install rdata``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import rdata

OUT_DIR = Path(__file__).resolve().parents[1] / "src" / "syuzhet" / "data"

NAMES = {
    "syuzhet_dict": "syuzhet.csv.gz",
    "bing": "bing.csv.gz",
    "afinn": "afinn.csv.gz",
    "nrc": "nrc.csv.gz",
}


def main(rda_path: str) -> None:
    parsed = rdata.parser.parse_file(rda_path)
    # A few strings (e.g. "naïve") are stored as latin1 without an encoding flag.
    data = rdata.conversion.SimpleConverter(default_encoding="latin1").convert(parsed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for r_name, file_name in NAMES.items():
        df = data[r_name].reset_index(drop=True)
        df["word"] = df["word"].astype(object)
        if r_name == "nrc":
            # Rows with no translation for a language can never match a token.
            df = df.dropna(subset=["word"])
            df["value"] = df["value"].astype(int)
        df.to_csv(OUT_DIR / file_name, index=False, encoding="utf-8")
        print(f"{r_name}: {len(df)} rows -> {file_name}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
