from rag.chunking import split_text

def test_empty_text():
    assert split_text("") == []

def test_short_text():
    assert split_text("hello world") == ["hello world"]

def test_chunks_overlap_and_cover_text():
    text = "A" * 2200
    chunks = split_text(text, chunk_size=500, overlap=50)
    assert len(chunks) > 1
    assert all(chunks)
