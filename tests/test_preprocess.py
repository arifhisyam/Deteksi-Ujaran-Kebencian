import pandas as pd

from src.data_utils import basic_clean, get_splits, normalize_text


def test_basic_clean_removes_twitter_tokens():
    assert basic_clean("RT USER siapa itu URL") == "siapa itu"


def test_basic_clean_removes_broken_emoji_bytes():
    assert basic_clean("lucu banget \\xf0\\x9f\\x98\\x84'") == "lucu banget"


def test_basic_clean_unescapes_html():
    assert basic_clean("A &amp; B") == "A & B"


def test_basic_clean_unescapes_double_escaped_html():
    assert basic_clean("A &amp;amp; B") == "A & B"


def test_normalize_text_handles_slang_and_repeated_letters():
    slang = {"gue": "saya"}
    assert normalize_text("Gue BEGO bangeeet!!!", slang) == "saya bego banget"


def test_get_splits_sizes_and_no_overlap():
    df = pd.DataFrame(
        {"text": [f"teks {i}" for i in range(200)], "HS": [i % 2 for i in range(200)]}
    )
    train, val, test = get_splits(df)
    assert (len(train), len(val), len(test)) == (160, 20, 20)
    assert set(train["text"]).isdisjoint(val["text"])
    assert set(train["text"]).isdisjoint(test["text"])
    assert set(val["text"]).isdisjoint(test["text"])
    # proporsi kelas dijaga
    assert train["HS"].mean() == 0.5 and test["HS"].mean() == 0.5
