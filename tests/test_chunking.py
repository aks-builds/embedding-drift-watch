import pytest

from embedding_drift_watch.chunking import ChunkConfig


def test_default_config():
    config = ChunkConfig()
    assert config.size == 200
    assert config.overlap == 0
    assert config.unit == "char"


def test_rejects_non_positive_size():
    with pytest.raises(ValueError):
        ChunkConfig(size=0)


def test_rejects_overlap_larger_than_size():
    with pytest.raises(ValueError):
        ChunkConfig(size=10, overlap=10)


def test_rejects_unknown_unit():
    with pytest.raises(ValueError):
        ChunkConfig(unit="sentence")


from embedding_drift_watch.chunking import chunk_text


def test_chunk_text_empty_returns_empty_list():
    assert chunk_text("") == []


def test_chunk_text_char_no_overlap():
    text = "a" * 10
    chunks = chunk_text(text, ChunkConfig(size=4, overlap=0, unit="char"))
    assert chunks == ["aaaa", "aaaa", "aa"]


def test_chunk_text_word_unit():
    text = "one two three four five"
    chunks = chunk_text(text, ChunkConfig(size=2, overlap=0, unit="word"))
    assert chunks == ["one two", "three four", "five"]


def test_chunk_text_shorter_than_size_returns_single_chunk():
    chunks = chunk_text("hi", ChunkConfig(size=10))
    assert chunks == ["hi"]


def test_chunk_text_with_overlap_does_not_duplicate_trailing_chunk():
    text = "abcdefghij"  # length 10
    chunks = chunk_text(text, ChunkConfig(size=4, overlap=2, unit="char"))
    assert len(chunks) == 4
    assert chunks[-1] == "ghij"
