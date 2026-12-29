from search import search


class FakeCursor:
    def __init__(self):
        self.query = None
        self.params = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def execute(self, query, params):
        self.query = query
        self.params = params

    def fetchall(self):
        return [
            ("Annual leave is 20 days.", "company_policy.pdf", 1, 0.2),
        ]


class FakeConnection:
    def __init__(self):
        self.fake_cursor = FakeCursor()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def cursor(self):
        return self.fake_cursor


def setup_search_mocks(monkeypatch):
    connection = FakeConnection()

    monkeypatch.setattr(
        "search.embed",
        lambda texts: [[0.1, 0.2, 0.3]],
    )
    monkeypatch.setattr(
        "search.psycopg.connect",
        lambda database_url: connection,
    )
    monkeypatch.setattr(
        "search.register_vector",
        lambda conn: None,
    )

    return connection


def test_search_filters_by_document_id(monkeypatch):
    connection = setup_search_mocks(monkeypatch)

    results = search(
        "What is annual leave?",
        limit=5,
        document_id=1,
    )

    query = connection.fake_cursor.query
    params = connection.fake_cursor.params

    assert "WHERE document_id = %s" in query
    assert params[1] == 1
    assert results[0][1] == "company_policy.pdf"


def test_search_without_document_id_uses_all_documents(monkeypatch):
    connection = setup_search_mocks(monkeypatch)

    search(
        "What is annual leave?",
        limit=5,
    )

    query = connection.fake_cursor.query
    params = connection.fake_cursor.params

    assert "WHERE document_id = %s" not in query
    assert len(params) == 3


def test_search_document_id_is_parameterized(monkeypatch):
    connection = setup_search_mocks(monkeypatch)

    search(
        "What is annual leave?",
        document_id=123,
    )

    query = connection.fake_cursor.query
    params = connection.fake_cursor.params

    assert "123" not in query
    assert "WHERE document_id = %s" in query
    assert 123 in params


from search import reciprocal_rank_fusion


def test_rrf_combines_both_result_lists():
    vector_results = [
        ("A", "doc.pdf", 1, 0.1),
        ("B", "doc.pdf", 2, 0.2),
    ]

    keyword_results = [
        ("B", "doc.pdf", 2, 0.9),
        ("A", "doc.pdf", 1, 0.8),
    ]

    results = reciprocal_rank_fusion(
        vector_results,
        keyword_results,
    )

    assert results[0][0] == "A"
    assert results[1][0] == "B"


def test_rrf_keeps_documents_from_single_result_list():
    vector_results = [
        ("A", "doc.pdf", 1, 0.1),
    ]

    results = reciprocal_rank_fusion(
        vector_results,
        [],
    )

    assert len(results) == 1
    assert results[0][0] == "A"


def test_rrf_handles_empty_result_lists():
    results = reciprocal_rank_fusion([], [])

    assert results == []


def test_rrf_rewards_documents_found_in_both_lists():
    vector_results = [
        ("A", "doc.pdf", 1, 0.1),
        ("B", "doc.pdf", 2, 0.2),
    ]

    keyword_results = [
        ("B", "doc.pdf", 2, 0.9),
        ("C", "doc.pdf", 3, 0.8),
    ]

    results = reciprocal_rank_fusion(
        vector_results,
        keyword_results,
    )

    assert results[0][0] == "B"
