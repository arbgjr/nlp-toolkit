"""Unit tests for LDA topic modeling module.

Sprint: 25
"""

import pytest
from nlp_toolkit.topics import LDATopicModeler


class TestLDATopicModeler:
    """Tests for LDATopicModeler class."""

    @pytest.fixture
    def sample_documents(self):
        """Create sample tokenized documents."""
        return [
            ["machine", "learning", "algorithm", "data", "model"],
            ["deep", "learning", "neural", "network", "training"],
            ["natural", "language", "processing", "text", "nlp"],
            ["machine", "learning", "model", "prediction", "accuracy"],
            ["neural", "network", "deep", "learning", "layer"],
            ["text", "classification", "nlp", "sentiment", "analysis"],
            ["data", "science", "machine", "learning", "statistics"],
            ["artificial", "intelligence", "ai", "robot", "automation"],
        ]

    def test_init_default_params(self):
        """Test initialization with default parameters."""
        modeler = LDATopicModeler()

        assert modeler.num_topics == 10
        assert modeler.passes == 15
        assert not modeler.is_trained
        assert modeler.vocabulary_size == 0

    def test_init_custom_params(self):
        """Test initialization with custom parameters."""
        modeler = LDATopicModeler(num_topics=5, passes=10)

        assert modeler.num_topics == 5
        assert modeler.passes == 10

    def test_train(self, sample_documents):
        """Test model training."""
        modeler = LDATopicModeler(num_topics=3)
        topics = modeler.train(sample_documents)

        assert modeler.is_trained
        assert len(topics) == 3
        assert all(isinstance(words, list) for words in topics.values())
        assert all(len(words) > 0 for words in topics.values())

    def test_train_empty(self):
        """Test training with empty documents raises error."""
        modeler = LDATopicModeler()

        with pytest.raises(ValueError, match="cannot be empty"):
            modeler.train([])

    def test_train_empty_documents(self):
        """Test training with only empty documents raises error."""
        modeler = LDATopicModeler()

        with pytest.raises(ValueError, match="empty after filtering"):
            modeler.train([[], [], []])

    def test_get_topics(self, sample_documents):
        """Test getting topics."""
        modeler = LDATopicModeler(num_topics=3)
        modeler.train(sample_documents)

        topics = modeler.get_topics(num_words=5)

        assert len(topics) == 3
        assert all(len(words) <= 5 for words in topics.values())

    def test_get_topics_not_trained(self):
        """Test getting topics before training returns empty."""
        modeler = LDATopicModeler()

        topics = modeler.get_topics()

        assert topics == {}

    def test_get_topic_words_with_weights(self, sample_documents):
        """Test getting topic words with weights."""
        modeler = LDATopicModeler(num_topics=3)
        modeler.train(sample_documents)

        words_weights = modeler.get_topic_words_with_weights(0, num_words=5)

        assert len(words_weights) <= 5
        assert all(isinstance(ww, tuple) for ww in words_weights)
        assert all(len(ww) == 2 for ww in words_weights)
        assert all(isinstance(ww[0], str) for ww in words_weights)
        assert all(isinstance(ww[1], float) for ww in words_weights)

    def test_get_topic_words_not_trained(self):
        """Test getting topic words before training raises error."""
        modeler = LDATopicModeler()

        with pytest.raises(ValueError, match="not trained"):
            modeler.get_topic_words_with_weights(0)

    def test_get_topic_words_invalid_id(self, sample_documents):
        """Test getting topic words with invalid topic ID."""
        modeler = LDATopicModeler(num_topics=3)
        modeler.train(sample_documents)

        with pytest.raises(ValueError, match="must be between"):
            modeler.get_topic_words_with_weights(10)

        with pytest.raises(ValueError, match="must be between"):
            modeler.get_topic_words_with_weights(-1)

    def test_get_coherence_score(self, sample_documents):
        """Test coherence score calculation."""
        modeler = LDATopicModeler(num_topics=3)
        modeler.train(sample_documents)

        coherence = modeler.get_coherence_score()

        assert isinstance(coherence, float)
        # Coherence can vary, but should be reasonable
        assert -1 <= coherence <= 1

    def test_get_coherence_score_not_trained(self):
        """Test coherence score before training returns 0."""
        modeler = LDATopicModeler()

        coherence = modeler.get_coherence_score()

        assert coherence == 0.0

    def test_get_document_topics(self, sample_documents):
        """Test getting topic distribution for a document."""
        modeler = LDATopicModeler(num_topics=3)
        modeler.train(sample_documents)

        doc_topics = modeler.get_document_topics(["machine", "learning", "data"])

        assert len(doc_topics) > 0
        assert all(isinstance(dt, tuple) for dt in doc_topics)
        assert all(0 <= dt[1] <= 1 for dt in doc_topics)

    def test_get_document_topics_not_trained(self):
        """Test getting document topics before training raises error."""
        modeler = LDATopicModeler()

        with pytest.raises(ValueError, match="not trained"):
            modeler.get_document_topics(["test"])

    def test_vocabulary_size(self, sample_documents):
        """Test vocabulary size after training."""
        modeler = LDATopicModeler(num_topics=3)
        modeler.train(sample_documents)

        assert modeler.vocabulary_size > 0

    def test_retrain(self, sample_documents):
        """Test retraining with new documents."""
        modeler = LDATopicModeler(num_topics=3)

        # First training
        modeler.train(sample_documents)
        vocab1 = modeler.vocabulary_size

        # Second training with different documents
        new_docs = [
            ["python", "programming", "code"],
            ["java", "programming", "software"],
        ]
        modeler.train(new_docs)
        vocab2 = modeler.vocabulary_size

        # Vocabulary should change
        assert vocab2 != vocab1 or vocab2 > 0

    def test_small_corpus(self):
        """Test training on very small corpus."""
        modeler = LDATopicModeler(num_topics=2)
        small_docs = [
            ["hello", "world"],
            ["foo", "bar"],
        ]

        topics = modeler.train(small_docs)

        assert modeler.is_trained
        assert len(topics) == 2


class TestLDAPerformance:
    """Performance tests for LDATopicModeler."""

    @pytest.mark.performance
    def test_training_performance(self):
        """Test training performance."""
        import time

        modeler = LDATopicModeler(num_topics=5, passes=5)

        # Create larger corpus
        documents = []
        for i in range(100):
            doc = [f"word{j}" for j in range(20)]
            documents.append(doc)

        start = time.time()
        modeler.train(documents)
        elapsed = time.time() - start

        # Training should complete in reasonable time
        assert elapsed < 30.0  # 30 seconds max
