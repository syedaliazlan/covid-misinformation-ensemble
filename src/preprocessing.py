"""Text preprocessing for the CONSTRAINT misinformation pipeline.

The cleaning pipeline mirrors the one used in the original MSc dissertation:

1. Strip URLs, mentions, hashtags, emojis, smileys, reserved words, and numbers
   using the `tweet-preprocessor` library.
2. Remove a fixed set of punctuation and special characters.
3. Lowercase the text.
4. Tokenise on whitespace and remove English stopwords (NLTK list).
5. Re-join into a single string for downstream TF-IDF vectorisation.

The function returns the cleaned string. NaN inputs are coerced to the empty
string to keep the pipeline robust against missing rows in the source CSVs.
"""

from __future__ import annotations

import re
from typing import Iterable

import pandas as pd
import preprocessor as tp
from nltk.corpus import stopwords

# Configure tweet-preprocessor once at import time.
tp.set_options(
    tp.OPT.URL,
    tp.OPT.EMOJI,
    tp.OPT.MENTION,
    tp.OPT.HASHTAG,
    tp.OPT.RESERVED,
    tp.OPT.SMILEY,
    tp.OPT.NUMBER,
)

# Load the NLTK English stopword list once. The caller is expected to have run
# `python -m nltk.downloader stopwords` at least once on the host.
_STOPWORDS = set(stopwords.words("english"))

# A conservative punctuation/symbol set to strip after tweet-preprocessor.
_PUNCT_RE = re.compile(r"[,?.!_'\";:@#%^&*(){}\\/\[\]%-]")


def clean_text(text: object) -> str:
    """Apply the full cleaning pipeline to a single text string.

    Parameters
    ----------
    text : object
        A string, or any object that should be coerced to one. NaN/None
        values are treated as the empty string.

    Returns
    -------
    str
        The cleaned text, ready for TF-IDF vectorisation.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text)
    s = tp.clean(s)
    s = _PUNCT_RE.sub("", s)
    s = s.lower()
    tokens = [tok for tok in s.split() if tok and tok not in _STOPWORDS]
    return " ".join(tokens)


def clean_series(texts: Iterable[object]) -> pd.Series:
    """Apply `clean_text` over an iterable of texts and return a pandas Series."""
    return pd.Series([clean_text(t) for t in texts])
