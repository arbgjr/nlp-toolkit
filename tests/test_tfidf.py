"""Unit tests for TF-IDF module.

Sprint: 25
"""

import pytest
from nlp_toolkit.tfidf import TFIDFScorer, KeywordExtractor


class TestTFIDFScorer:
    """Tests for TFIDFScorer class."""

    def test_init_default_params(self):
        """Test initialization with default parameters."""
        scorer = TFIDFScorer()
        assert scorer.max_features == 10000
        assert not scorer.is_fitted
        assert scorer.vocabulary_size == 0

    def test_init_custom_params(self):
        """Test initialization with custom parameters."""
        scorer = TFIDFScorer(max_features=5000, ngram_range=(1, 2))
        assert scorer.max_features == 5000

    def test_fit(self):
        """Test fitting on documents."""
        scorer = TFIDFScorer()
        documents = ["hello world", "foo bar", "hello foo"]
        scorer.fit(documents)

        assert scorer.is_fitted
        assert scorer.vocabulary_size > 0

    def test_fit_empty(self):
        """Test fitting on empty document list."""
        scorer = TFIDFScorer()
        scorer.fit([])

        assert not scorer.is_fitted

    def test_transform(self):
        """Test transforming documents."""
        scorer = TFIDFScorer()
        documents = ["hello world", "foo bar"]
        scorer.fit(documents)

        vectors = scorer.transform(["hello"])
        assert vectors.shape[0] == 1

    def test_transform_not_fitted(self):
        """Test transform raises error when not fitted."""
        scorer = TFIDFScorer()

        with pytest.raises(ValueError, match="must be fitted"):
            scorer.transform(["hello"])

    def test_fit_transform(self):
        """Test fit_transform convenience method."""
        scorer = TFIDFScorer()
        documents = ["hello world", "foo bar"]

        vectors = scorer.fit_transform(documents)

        assert scorer.is_fitted
        assert vectors.shape[0] == 2

    def test_extract(self):
        """Test keyword extraction."""
        scorer = TFIDFScorer()
        documents = [
            "machine learning is great",
            "deep learning is amazing",
            "natural language processing",
        ]
        scorer.fit(documents)

        keywords = scorer.extract("machine learning", top_k=5)

        assert len(keywords) > 0
        assert all(isinstance(kw, tuple) for kw in keywords)
        assert all(len(kw) == 2 for kw in keywords)
        assert all(isinstance(kw[0], str) for kw in keywords)
        assert all(isinstance(kw[1], float) for kw in keywords)

    def test_extract_not_fitted(self):
        """Test extract raises error when not fitted."""
        scorer = TFIDFScorer()

        with pytest.raises(ValueError, match="must be fitted"):
            scorer.extract("hello")

    def test_extract_top_k(self):
        """Test keyword extraction respects top_k."""
        scorer = TFIDFScorer()
        documents = ["word1 word2 word3 word4 word5"]
        scorer.fit(documents)

        keywords = scorer.extract("word1 word2 word3 word4 word5", top_k=2)

        assert len(keywords) <= 2

    def test_similarity(self):
        """Test document similarity."""
        scorer = TFIDFScorer()
        documents = ["hello world", "hello earth", "foo bar"]
        scorer.fit(documents)

        sim1 = scorer.similarity("hello world", "hello earth")
        sim2 = scorer.similarity("hello world", "foo bar")

        assert 0 <= sim1 <= 1
        assert 0 <= sim2 <= 1
        assert sim1 > sim2  # "hello world" more similar to "hello earth"

    def test_similarity_identical(self):
        """Test similarity of identical texts is 1.0."""
        scorer = TFIDFScorer()
        documents = ["hello world"]
        scorer.fit(documents)

        sim = scorer.similarity("hello world", "hello world")
        assert sim == pytest.approx(1.0, abs=0.01)

    def test_similarity_not_fitted(self):
        """Test similarity raises error when not fitted."""
        scorer = TFIDFScorer()

        with pytest.raises(ValueError, match="must be fitted"):
            scorer.similarity("hello", "world")

    def test_batch_similarity(self):
        """Test batch similarity computation."""
        scorer = TFIDFScorer()
        documents = ["hello world", "hello earth", "foo bar"]
        scorer.fit(documents)

        sims = scorer.batch_similarity("hello", documents)

        assert len(sims) == 3
        assert all(0 <= s <= 1 for s in sims)


class TestKeywordExtractor:
    """Tests for KeywordExtractor class."""

    def test_init(self):
        """Test initialization."""
        extractor = KeywordExtractor()
        assert not extractor.is_fitted

    def test_fit(self):
        """Test fitting."""
        extractor = KeywordExtractor()
        documents = ["machine learning", "deep learning", "natural language"]
        extractor.fit(documents)

        assert extractor.is_fitted

    def test_extract(self):
        """Test keyword extraction."""
        extractor = KeywordExtractor()
        documents = [
            "machine learning algorithms",
            "deep learning models",
            "natural language understanding",
        ]
        extractor.fit(documents)

        keywords = extractor.extract("machine learning", top_k=3)

        assert len(keywords) > 0
        assert all(isinstance(kw, tuple) for kw in keywords)

    def test_extract_not_fitted(self):
        """Test extract raises error when not fitted."""
        extractor = KeywordExtractor()

        with pytest.raises(ValueError):
            extractor.extract("hello")

    def test_bigrams(self):
        """Test that bigrams are extracted."""
        extractor = KeywordExtractor(ngram_range=(1, 2))
        documents = ["machine learning is great", "deep learning rocks"]
        extractor.fit(documents)

        keywords = extractor.extract("machine learning", top_k=10)
        keyword_strings = [kw[0] for kw in keywords]

        # Should find bigram "machine learning"
        assert any(" " in kw for kw in keyword_strings) or "machine" in keyword_strings
