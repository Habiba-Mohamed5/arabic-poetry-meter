"""Text cleaning: what survives and what does not."""

import normalize


def test_clean_keeps_diacritics():
    text = "أَلا لَيتَ الشَبابَ يَعودُ يَوماً"
    assert normalize.clean(text) == text


def test_clean_drops_tatweel_urls_digits_and_latin():
    text = "يا طـــيفُ 12 https://example.com zzz مَضجَعي"
    assert normalize.clean(text) == "يا طيفُ مَضجَعي"


def test_clean_keeps_the_hemistich_marker():
    # the "*" separating the two halves of a line carries real information
    assert normalize.clean("أَلا لَيتَ * فَأُخبِرَهُ") == "أَلا لَيتَ * فَأُخبِرَهُ"


def test_clean_collapses_whitespace():
    assert normalize.clean("  يا    طيفُ \n ما  ") == "يا طيفُ ما"


def test_undiacritized_removes_every_vowel_mark():
    assert normalize.undiacritized("أَلا لَيتَ الشَبابَ") == "ألا ليت الشباب"


def test_undiacritized_is_a_subset_of_clean():
    text = "قِفا نَبكِ مِن ذِكرى حَبيبٍ وَمَنزِلِ"
    clean = normalize.clean(text)
    plain = normalize.undiacritized(text)
    assert len(plain) < len(clean)
    assert set(plain) <= set(clean) | {" "}


def test_verse_joins_the_two_hemistichs_with_the_marker():
    assert normalize.verse("قِفا نَبكِ", "مِن ذِكرى") == "قِفا نَبكِ * مِن ذِكرى"


def test_verse_survives_a_missing_half():
    assert normalize.verse("قِفا نَبكِ", None) == "قِفا نَبكِ *"


def test_non_string_input_does_not_crash():
    assert normalize.clean(None) == ""
