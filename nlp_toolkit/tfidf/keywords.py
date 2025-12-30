"""Keyword extraction using TF-IDF.

Sprint: 25
Origin: NLP techniques.pdf - TF-IDF for keyword extraction
"""

from nlp_toolkit.tfidf.scorer import TFIDFScorer


class KeywordExtractor:
    """Keyword extractor using TF-IDF scoring.

    This class provides a simplified interface for keyword extraction,
    wrapping TFIDFScorer with sensible defaults for keyword extraction tasks.

    Example:
        >>> extractor = KeywordExtractor()
        >>> extractor.fit(corpus)
        >>> keywords = extractor.extract("machine learning is transforming AI")
        >>> print(keywords)  # [("machine", 0.5), ("learning", 0.4), ...]
    """

    def __init__(
        self,
        max_features: int = 10000,
        ngram_range: tuple[int, int] = (1, 2),
    ):
        """Initialize keyword extractor.

        Args:
            max_features: Maximum vocabulary size.
            ngram_range: Range of n-grams to consider.
                        (1, 2) extracts both unigrams and bigrams.
        """
        self._scorer = TFIDFScorer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=1,
            max_df=0.95,  # Exclude very common terms
            sublinear_tf=True,
        )

    def fit(self, documents: list[str]) -> None:
        """Fit extractor on document corpus.

        Args:
            documents: List of documents to build vocabulary from.
        """
        self._scorer.fit(documents)

    def extract(self, text: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Extract top keywords from text.

        Args:
            text: Input text to extract keywords from.
            top_k: Maximum number of keywords to return.

        Returns:
            List of (keyword, score) tuples sorted by importance.

        Raises:
            ValueError: If extractor has not been fitted.
        """
        return self._scorer.extract(text, top_k=top_k)

    @property
    def is_fitted(self) -> bool:
        """Check if extractor has been fitted."""
        return self._scorer.is_fitted


__all__ = ["KeywordExtractor"]
