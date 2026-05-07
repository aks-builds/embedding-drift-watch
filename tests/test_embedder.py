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


import numpy as np

from embedding_drift_watch.embedder import normalize


def test_normalize_unit_length():
    vec = np.array([3.0, 4.0])
    result = normalize(vec)
    assert np.isclose(np.linalg.norm(result), 1.0)


def test_normalize_zero_vector_stays_zero():
    vec = np.zeros(5)
    result = normalize(vec)
    assert np.array_equal(result, vec)


from embedding_drift_watch.embedder import EmbedderConfig, HashingEmbedder


def test_embed_returns_correct_dimension():
    embedder = HashingEmbedder(EmbedderConfig(dims=32))
    vec = embedder.embed("hello world")
    assert vec.shape == (32,)


def test_embed_is_deterministic():
    embedder = HashingEmbedder(EmbedderConfig())
    a = embedder.embed("some canary text")
    b = embedder.embed("some canary text")
    assert (a == b).all()


def test_embed_many_stacks_vectors():
    embedder = HashingEmbedder(EmbedderConfig(dims=16))
    matrix = embedder.embed_many(["a", "b", "c"])
    assert matrix.shape == (3, 16)


def test_embed_many_empty_list():
    embedder = HashingEmbedder(EmbedderConfig(dims=16))
    matrix = embedder.embed_many([])
    assert matrix.shape == (0, 16)


def test_embed_empty_string_is_zero_vector():
    embedder = HashingEmbedder(EmbedderConfig(dims=16))
    vec = embedder.embed("")
    assert np.array_equal(vec, np.zeros(16))


def test_embed_nonempty_text_is_unit_length():
    embedder = HashingEmbedder(EmbedderConfig())
    vec = embedder.embed("canary document about retrieval")
    assert np.isclose(np.linalg.norm(vec), 1.0)


def test_embedder_config_supports_custom_name_and_version():
    config = EmbedderConfig(name="custom-hasher", version="7")
    embedder = HashingEmbedder(config)
    assert embedder.config.name == "custom-hasher"
    assert embedder.config.version == "7"


def test_embed_uses_cache_for_repeated_text():
    embedder = HashingEmbedder(EmbedderConfig(dims=16))
    first = embedder.embed("repeated text")
    second = embedder.embed("repeated text")
    assert first is second


def test_cache_is_isolated_between_embedder_instances():
    a = HashingEmbedder(EmbedderConfig(dims=16))
    b = HashingEmbedder(EmbedderConfig(dims=16, ngram_size=1))
    a.embed("shared text")
    b.embed("shared text")
    assert not (a.embed("shared text") == b.embed("shared text")).all()
