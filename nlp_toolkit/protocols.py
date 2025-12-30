"""Protocol definitions for NLP Toolkit components.

This module defines the interfaces for all NLP components using Python's
Protocol system for structural subtyping (duck typing with type hints).

Sprint: 25
Origin: NLP techniques.pdf - "10 Basic NLP Before LLM techniques"
"""

from typing import Protocol, runtime_checkable


@runtime_checkable
class LexicalRanker(Protocol):
    """Protocol for lexical ranking implementations.

    Implementations should provide document indexing and search capabilities
    using lexical (term-based) ranking algorithms like BM25.
    """

    def index(self, documents: list[str], doc_ids: list[str] | None = None) -> None:
        """Index documents for search.

        Args:
            documents: List of document texts to index.
            doc_ids: Optional list of document identifiers. If not provided,
                    indices will be used as identifiers.
        """
        ...

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Search indexed documents.

        Args:
            query: Search query string.
            top_k: Maximum number of results to return.

        Returns:
            List of (doc_id, score) tuples sorted by relevance score descending.
        """
        ...


@runtime_checkable
class KeywordExtractor(Protocol):
    """Protocol for keyword extraction implementations.

    Implementations should extract the most important keywords from text
    with associated importance scores.
    """

    def extract(self, text: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Extract top keywords from text.

        Args:
            text: Input text to extract keywords from.
            top_k: Maximum number of keywords to return.

        Returns:
            List of (keyword, score) tuples sorted by importance score descending.
        """
        ...


@runtime_checkable
class DocumentSimilarity(Protocol):
    """Protocol for document similarity implementations.

    Implementations should compute similarity scores between documents
    or text snippets.
    """

    def fit(self, documents: list[str]) -> None:
        """Fit the similarity model on a corpus.

        Args:
            documents: List of documents to build the similarity model from.
        """
        ...

    def similarity(self, text1: str, text2: str) -> float:
        """Compute similarity between two texts.

        Args:
            text1: First text.
            text2: Second text.

        Returns:
            Similarity score between 0.0 and 1.0.
        """
        ...


@runtime_checkable
class SentimentAnalyzer(Protocol):
    """Protocol for sentiment analysis implementations.

    Implementations should analyze text sentiment and return classification
    with confidence scores.
    """

    def analyze(self, text: str) -> dict[str, any]:
        """Analyze sentiment of text.

        Args:
            text: Input text to analyze.

        Returns:
            Dictionary with keys:
                - 'sentiment': 'positive', 'negative', or 'neutral'
                - 'confidence': float between 0.0 and 1.0
                - 'scores': dict with detailed scores
        """
        ...

    def is_negative(self, text: str, threshold: float = -0.3) -> bool:
        """Fast check for negative sentiment.

        Args:
            text: Input text to check.
            threshold: Compound score threshold for negative classification.

        Returns:
            True if text has negative sentiment below threshold.
        """
        ...


@runtime_checkable
class TopicModeler(Protocol):
    """Protocol for topic modeling implementations.

    Implementations should discover latent topics from a document corpus
    and provide topic-word distributions.
    """

    def train(self, documents: list[list[str]]) -> dict[int, list[str]]:
        """Train topic model on tokenized documents.

        Args:
            documents: List of tokenized documents (each document is a list of tokens).

        Returns:
            Dictionary mapping topic_id to list of top words for that topic.
        """
        ...

    def get_topics(self, num_words: int = 10) -> dict[int, list[str]]:
        """Get topic word lists.

        Args:
            num_words: Number of top words per topic.

        Returns:
            Dictionary mapping topic_id to list of top words.
        """
        ...

    def get_coherence_score(self) -> float:
        """Calculate topic coherence score.

        Returns:
            Coherence score (c_v metric). Higher is better, typically 0.3-0.7.
        """
        ...


__all__ = [
    "LexicalRanker",
    "KeywordExtractor",
    "DocumentSimilarity",
    "SentimentAnalyzer",
    "TopicModeler",
]
