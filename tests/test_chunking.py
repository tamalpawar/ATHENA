from athena.engine import _chunks

def test_chunks_empty():
    assert _chunks("") == []

def test_chunks_preserve_content():
    text = " ".join(["university"] * 500)
    result = _chunks(text)
    assert len(result) > 1
    assert all(result)
    assert "university" in " ".join(result)
