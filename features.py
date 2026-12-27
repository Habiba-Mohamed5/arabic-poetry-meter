"""Vectorisers for meter classification.

Character n-grams do the work here. A meter is a pattern of consonants and
short vowels ("مُتَفَاعِلُنْ"), not a set of words: two poems in the same meter
can share almost no vocabulary. Character n-grams from 1 to 5 catch the foot
patterns, and the unigrams catch the diacritics themselves.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

CHAR_KWARGS = dict(
    analyzer="char_wb",
    ngram_range=(1, 5),
    min_df=3,
    max_features=300_000,
    sublinear_tf=True,
    lowercase=False,
    dtype=np.float32,
)

WORD_KWARGS = dict(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=3,
    max_features=100_000,
    sublinear_tf=True,
    lowercase=False,
    token_pattern=r"(?u)\b\w+\b",
    dtype=np.float32,
)


def char_vectorizer(**overrides) -> TfidfVectorizer:
    return TfidfVectorizer(**{**CHAR_KWARGS, **overrides})


def word_vectorizer(**overrides) -> TfidfVectorizer:
    return TfidfVectorizer(**{**WORD_KWARGS, **overrides})


def combined_vectorizer(**overrides) -> FeatureUnion:
    return FeatureUnion([("char", char_vectorizer(**overrides)),
                         ("word", word_vectorizer(**overrides))])
