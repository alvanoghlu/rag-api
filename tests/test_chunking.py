import pytest

from chunking import chunk_text


def test_empty_text():
    assert chunk_text("") == []


def test_short_text():
    assert chunk_text("Hello world") == ["Hello world"]


def test_overlap():
    text = "A" * 450 + " " + "B" * 450

    chunks = chunk_text(text, size=500, overlap=50)

    assert len(chunks) >= 2
    assert "A" in chunks[0]
    assert "B" in chunks[1]


def test_last_chunk_is_not_lost():
    text = "word " * 250

    chunks = chunk_text(text, size=500, overlap=50)

    assert "".join(chunks).count("word") >= 250


def test_overlap_greater_than_or_equal_to_size():
    with pytest.raises(ValueError, match="Overlap must be smaller"):
        chunk_text("Some text", size=100, overlap=100)


def test_words_are_not_split():
    text = "word " * 200

    chunks = chunk_text(text, size=100, overlap=10)

    for chunk in chunks:
        assert not chunk.startswith(" ")
        assert not chunk.endswith(" ")


def test_invalid_size():
    with pytest.raises(ValueError, match="Size must be positive"):
        chunk_text("Some text", size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError, match="Size must be positive"):
        chunk_text("Some text", size=100, overlap=-1)


def test_small_last_chunk_is_merged():
    text = "A" * 500 + " " + "B" * 20

    chunks = chunk_text(text, size=500, overlap=50)

    assert len(chunks) == 1
    assert "B" in chunks[0]


def test_numbered_sections_are_separated():
    text = (
        "1. First Section\n"
        "First section content.\n"
        "2. Second Section\n"
        "Second section content."
    )

    chunks = chunk_text(text)

    assert len(chunks) == 2
    assert chunks[0].startswith("1. First Section")
    assert chunks[1].startswith("2. Second Section")


def test_support_request_section_stays_together():
    text = (
        "2. Finding Documents\n"
        "Find documents using the search field.\n"
        "3. Submitting a Support Request\n"
        "Choose Help Desk and select New Request. "
        "Pick the category that best matches your issue, "
        "enter a descriptive title, and explain the problem. "
        "Attach a screenshot only if it does not contain "
        "passwords or confidential data. "
        "Select Submit to create the request.\n"
        "4. Updating Your Profile\n"
        "Open your profile menu and select My Profile."
    )

    chunks = chunk_text(text)

    support_chunks = [
        chunk for chunk in chunks if "3. Submitting a Support Request" in chunk
    ]

    assert len(support_chunks) == 1
    assert "Choose Help Desk" in support_chunks[0]
    assert "Select Submit to create the request" in support_chunks[0]
    assert "4. Updating Your Profile" not in support_chunks[0]


def test_faq_questions_and_answers_are_separated():
    text = (
        "Northstar Employee FAQ\n"
        "Training sample document.\n"
        "How do I request annual leave?\n"
        "Submit a leave request to your manager.\n"
        "When is payday?\n"
        "Salaries are normally paid on the last working day.\n"
        "Who should I contact about payroll errors?\n"
        "Send a message to People Operations."
    )

    chunks = chunk_text(text)

    assert len(chunks) == 3

    assert chunks[0].startswith("How do I request annual leave?")
    assert "Submit a leave request" in chunks[0]

    assert chunks[1].startswith("When is payday?")
    assert "last working day" in chunks[1]

    assert chunks[2].startswith("Who should I contact about payroll errors?")
    assert "People Operations" in chunks[2]


def test_faq_preamble_is_excluded():
    text = (
        "Northstar Employee FAQ\n"
        "Training sample document.\n"
        "When is payday?\n"
        "Salaries are paid monthly.\n"
        "Can I work remotely?\n"
        "Remote work requires manager approval."
    )

    chunks = chunk_text(text)

    assert len(chunks) == 2

    for chunk in chunks:
        assert "Training sample document" not in chunk
        assert "Northstar Employee FAQ" not in chunk


def test_single_question_does_not_trigger_faq_detection():
    text = "How can I reset my password?\nSelect Forgot password on the sign-in page."

    chunks = chunk_text(text)

    assert len(chunks) == 1
    assert "Forgot password" in chunks[0]
