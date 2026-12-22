from rag import build_context, load_system_prompt


def test_build_context():
    results = [
        (
            "Employees can work remotely.",
            "company_policy.pdf",
            3,
            0.25,
        )
    ]

    context = build_context(results)

    assert "<context>" in context
    assert '<chunk source="company_policy.pdf" page="3">' in context
    assert "Employees can work remotely." in context
    assert "</context>" in context


def test_build_context_escapes_xml_characters():
    results = [
        (
            "A < B & C > D",
            "policy.pdf",
            1,
            0.2,
        )
    ]

    context = build_context(results)

    assert "A &lt; B &amp; C &gt; D" in context


def test_load_system_prompt():
    prompt = load_system_prompt()

    assert "ONLY" in prompt
    assert "I don't know." in prompt
