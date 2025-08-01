from embedding_drift_watch.embedder import _char_ngrams


def test_char_ngrams_basic():
    assert _char_ngrams("hello", 3) == ["hel", "ell", "llo"]


def test_char_ngrams_shorter_than_n_returns_whole_text():
    assert _char_ngrams("hi", 3) == ["hi"]


def test_char_ngrams_empty_text():
    assert _char_ngrams("", 3) == []
