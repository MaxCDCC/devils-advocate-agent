from devils_advocate import rag


def test_short_text_stays_whole():
    assert rag.chunk("A short provision. With two sentences.") == ["A short provision. With two sentences."]


def test_long_text_is_split_on_sentence_boundaries_without_loss():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(40))
    chunks = rag.chunk(text, max_words=50)
    assert len(chunks) > 1
    assert all(c.endswith(".") for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_in_england():
    assert rag.in_england("") and rag.in_england("E+W") and rag.in_england("E+W+S+N.I.")
    assert not rag.in_england("S") and not rag.in_england("W") and not rag.in_england("N.I.")
