from embedding_drift_watch.embedder import _char_ngrams


def test_char_ngrams_basic():
    assert _char_ngrams("hello", 3) == ["hel", "ell", "llo"]


def test_char_ngrams_shorter_than_n_returns_whole_text():
    assert _char_ngrams("hi", 3) == ["hi"]


def test_char_ngrams_empty_text():
    assert _char_ngrams("", 3) == []


from embedding_drift_watch.embedder import EmbedderConfig


def test_embedder_config_defaults():
    config = EmbedderConfig()
    assert config.dims == 256
    assert config.ngram_size == 3
    assert config.name == "hashing-char-ngram"


def test_embedder_config_as_dict():
    config = EmbedderConfig(dims=64, ngram_size=2, name="x", version="2")
    assert config.as_dict() == {"dims": 64, "ngram_size": 2, "name": "x", "version": "2"}
