"""The vectorisers: shape, and the promise that char n-grams see the vowels."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import features
from normalize import clean, undiacritized

VERSE = "أَلا لَيتَ الشَبابَ يَعودُ يَوماً * فَأُخبِرَهُ بِما فَعَلَ المَشيبُ"


def fitted(vectorizer, texts):
    return vectorizer.fit_transform(texts)


def test_char_vectorizer_is_fitted_on_character_ngrams():
    vectorizer = features.char_vectorizer(min_df=1, max_features=None)
    vectorizer.fit([clean(VERSE)])
    names = vectorizer.get_feature_names_out()
    assert all(len(name) <= 5 for name in names)
    assert any(name.startswith(" ") for name in names)  # char_wb pads word edges


def test_word_vectorizer_uses_the_word_token_pattern():
    # \w does not include the vowel marks, so a diacritised word is tokenised
    # into its letter runs - the same thing the browser port does
    vectorizer = features.word_vectorizer(min_df=1, max_features=None)
    vectorizer.fit([clean(VERSE)])
    names = set(vectorizer.get_feature_names_out())
    assert "الش" in names
    assert "*" not in names  # the hemistich marker is not a word


def test_diacritics_reach_the_features():
    char = features.char_vectorizer(min_df=1, max_features=None)
    with_marks = char.fit_transform([clean(VERSE)])
    without = char.transform([undiacritized(VERSE)])
    assert with_marks.nnz > without.nnz


def test_vectors_are_l2_normalised_per_block():
    union = features.combined_vectorizer(min_df=1, max_features=None)
    matrix = union.fit_transform([clean(VERSE)])
    char_block = matrix[:, :len(union.transformer_list[0][1].get_feature_names_out())]
    norms = np.sqrt(char_block.multiply(char_block).sum(axis=1)).A1
    assert abs(float(norms[0]) - 1.0) < 1e-4


def test_sublinear_tf_is_on():
    assert features.CHAR_KWARGS["sublinear_tf"] is True
    assert features.WORD_KWARGS["sublinear_tf"] is True


def test_combined_vectorizer_stacks_both_blocks():
    union = features.combined_vectorizer(min_df=1, max_features=None)
    matrix = union.fit_transform([clean(VERSE)])
    char_only = TfidfVectorizer(**{**features.CHAR_KWARGS,
                                   "min_df": 1, "max_features": None})
    char_matrix = char_only.fit_transform([clean(VERSE)])
    assert matrix.shape[1] > char_matrix.shape[1]
