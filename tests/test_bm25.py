"""Unit tests for BM25 ranking module.

Sprint: 25
"""

import pytest
from nlp_toolkit.bm25 import BM25Ranker


class TestBM25Ranker:
    """Tests for BM25Ranker class."""

    def test_init_default_params(self):
        """Test initialization with default parameters."""
        ranker = BM25Ranker()
        assert ranker.k1 == 1.5
        assert ranker.b == 0.75
        assert not ranker.is_indexed
        assert ranker.corpus_size == 0

    def test_init_custom_params(self):
        """Test initialization with custom parameters."""
        ranker = BM25Ranker(k1=2.0, b=0.5)
        assert ranker.k1 == 2.0
        assert ranker.b == 0.5

    def test_index_documents(self):
        """Test document indexing."""
        ranker = BM25Ranker()
        documents = ["hello world", "foo bar baz", "hello foo"]
        ranker.index(documents)

        assert ranker.is_indexed
        assert ranker.corpus_size == 3

    def test_index_with_doc_ids(self):
        """Test indexing with custom document IDs."""
        ranker = BM25Ranker()
        documents = ["hello world", "foo bar"]
        doc_ids = ["doc1", "doc2"]
        ranker.index(documents, doc_ids)

        results = ranker.search("hello")
        assert len(results) > 0
        assert results[0][0] == "doc1"

    def test_index_empty_documents(self):
        """Test indexing empty document list."""
        ranker = BM25Ranker()
        ranker.index([])

        assert not ranker.is_indexed
        assert ranker.corpus_size == 0

    def test_index_doc_ids_mismatch(self):
        """Test indexing with mismatched doc_ids raises error."""
        ranker = BM25Ranker()
        documents = ["hello", "world"]
        doc_ids = ["doc1"]  # Wrong length

        with pytest.raises(ValueError, match="must match documents length"):
            ranker.index(documents, doc_ids)

    def test_search_basic(self):
        """Test basic search functionality."""
        ranker = BM25Ranker()
        documents = ["hello world", "foo bar", "hello foo"]
        ranker.index(documents)

        results = ranker.search("hello")

        assert len(results) == 2  # Two documents contain "hello"
        assert all(score > 0 for _, score in results)

    def test_search_top_k(self):
        """Test search with top_k limit."""
        ranker = BM25Ranker()
        documents = ["hello a", "hello b", "hello c", "hello d"]
        ranker.index(documents)

        results = ranker.search("hello", top_k=2)

        assert len(results) == 2

    def test_search_no_match(self):
        """Test search with no matching documents."""
        ranker = BM25Ranker()
        documents = ["hello world", "foo bar"]
        ranker.index(documents)

        results = ranker.search("xyz")

        assert len(results) == 0

    def test_search_empty_query(self):
        """Test search with empty query."""
        ranker = BM25Ranker()
        documents = ["hello world"]
        ranker.index(documents)

        results = ranker.search("")

        assert len(results) == 0

    def test_search_not_indexed(self):
        """Test search before indexing returns empty."""
        ranker = BM25Ranker()
        results = ranker.search("hello")

        assert len(results) == 0

    def test_search_ranking_order(self):
        """Test that results are ranked by score descending."""
        ranker = BM25Ranker()
        documents = [
            "machine learning",
            "machine learning machine learning",  # More occurrences = higher score
            "deep learning",
        ]
        ranker.index(documents)

        results = ranker.search("machine learning")

        assert len(results) == 2
        # Second doc (more machine learning) should rank higher
        assert results[0][0] == "1"
        assert results[0][1] >= results[1][1]

    def test_get_scores(self):
        """Test getting all document scores."""
        ranker = BM25Ranker()
        documents = ["hello world", "foo bar", "hello foo"]
        ranker.index(documents)

        scores = ranker.get_scores("hello")

        assert len(scores) == 3
        assert scores[0] > 0  # "hello world" matches
        assert scores[1] == 0  # "foo bar" doesn't match
        assert scores[2] > 0  # "hello foo" matches

    def test_case_insensitivity(self):
        """Test that search is case-insensitive."""
        ranker = BM25Ranker()
        documents = ["Hello World", "FOO BAR"]
        ranker.index(documents)

        results = ranker.search("hello")

        assert len(results) == 1
        assert results[0][0] == "0"

    def test_reindex(self):
        """Test that indexing new documents replaces old index."""
        ranker = BM25Ranker()

        ranker.index(["hello world"])
        assert ranker.corpus_size == 1

        ranker.index(["foo", "bar", "baz"])
        assert ranker.corpus_size == 3

        results = ranker.search("hello")
        assert len(results) == 0  # Old documents are gone


class TestBM25Performance:
    """Performance tests for BM25Ranker."""

    @pytest.mark.performance
    def test_index_performance(self):
        """Test indexing performance with many documents."""
        import time

        ranker = BM25Ranker()
        # Generate 1000 documents
        documents = [f"document number {i} with some content" for i in range(1000)]

        start = time.time()
        ranker.index(documents)
        elapsed = time.time() - start

        assert elapsed < 1.0  # Should complete in under 1 second
        assert ranker.corpus_size == 1000

    @pytest.mark.performance
    def test_search_performance(self):
        """Test search performance."""
        import time

        ranker = BM25Ranker()
        documents = [f"document number {i} with some content" for i in range(1000)]
        ranker.index(documents)

        start = time.time()
        for _ in range(100):
            ranker.search("document content", top_k=10)
        elapsed = time.time() - start

        # 100 searches should complete in under 1 second
        assert elapsed < 1.0
