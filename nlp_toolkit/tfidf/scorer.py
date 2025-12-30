"""TF-IDF scoring implementation.

TF-IDF (Term Frequency-Inverse Document Frequency) is BoW's smarter cousin.
It downweights common words and highlights unique terms. Still powers many
production search systems.

Sprint: 25
Origin: NLP techniques.pdf - "BoW's smarter cousin"
Reference: Salton & McGill, "Introduction to Modern Information Retrieval" (1983)
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TFIDFScorer:
    """TF-IDF scoring for keyword extraction and document similarity.

    TF-IDF downweights common words and highlights unique terms, making it
    great for keyword extraction and document similarity tasks.

    Attributes:
        max_features: Maximum vocabulary size.
        min_df: Minimum document frequency for a term to be included.
        max_df: Maximum document frequency for a term to be included.

    Example:
        >>> scorer = TFIDFScorer(max_features=10000)
        >>> scorer.fit(["machine learning is great", "deep learning rocks"])
        >>> keywords = scorer.extract("machine learning", top_k=3)
        >>> print(keywords)  # [("machine", 0.7), ("learning", 0.7)]
    """

    def __init__(
        self,
        max_features: int = 10000,
        min_df: int | float = 1,
        max_df: float = 1.0,
        ngram_range: tuple[int, int] = (1, 1),
        sublinear_tf: bool = True,
    ):
        """Initialize TF-IDF scorer.

        Args:
            max_features: Maximum number of features (vocabulary size).
            min_df: Minimum document frequency. If int, minimum count.
                   If float, minimum proportion of documents.
            max_df: Maximum document frequency as proportion.
            ngram_range: Range of n-grams to extract (min, max).
            sublinear_tf: Use sublinear TF scaling (1 + log(tf)).
        """
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf

        self._vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_range,
            sublinear_tf=sublinear_tf,
            lowercase=True,
        )
        self._matrix = None
        self._is_fitted = False

    def fit(self, documents: list[str]) -> None:
        """Fit TF-IDF vectorizer on document corpus.

        Args:
            documents: List of documents to fit on.
        """
        if not documents:
            self._matrix = None
            self._is_fitted = False
            return

        self._matrix = self._vectorizer.fit_transform(documents)
        self._is_fitted = True

    def transform(self, documents: list[str]) -> np.ndarray:
        """Transform documents to TF-IDF vectors.

        Args:
            documents: List of documents to transform.

        Returns:
            TF-IDF matrix (sparse).

        Raises:
            ValueError: If vectorizer has not been fitted.
        """
        if not self._is_fitted:
            raise ValueError("Vectorizer must be fitted before transform. Call fit() first.")

        return self._vectorizer.transform(documents)

    def fit_transform(self, documents: list[str]) -> np.ndarray:
        """Fit and transform documents to TF-IDF vectors.

        Args:
            documents: List of documents.

        Returns:
            TF-IDF matrix (sparse).
        """
        self.fit(documents)
        return self._matrix

    def extract(self, text: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Extract top keywords from text with TF-IDF scores.

        Args:
            text: Input text to extract keywords from.
            top_k: Maximum number of keywords to return.

        Returns:
            List of (keyword, score) tuples sorted by score descending.

        Raises:
            ValueError: If vectorizer has not been fitted.
        """
        if not self._is_fitted:
            raise ValueError("Vectorizer must be fitted before extract. Call fit() first.")

        vector = self._vectorizer.transform([text])
        feature_names = self._vectorizer.get_feature_names_out()
        scores = vector.toarray()[0]

        # Get indices of non-zero scores, sorted by score descending
        nonzero_indices = np.where(scores > 0)[0]
        if len(nonzero_indices) == 0:
            return []

        sorted_indices = nonzero_indices[np.argsort(scores[nonzero_indices])[::-1]]
        top_indices = sorted_indices[:top_k]

        return [(feature_names[i], float(scores[i])) for i in top_indices]

    def similarity(self, text1: str, text2: str) -> float:
        """Compute cosine similarity between two texts.

        Args:
            text1: First text.
            text2: Second text.

        Returns:
            Cosine similarity score between 0.0 and 1.0.

        Raises:
            ValueError: If vectorizer has not been fitted.
        """
        if not self._is_fitted:
            raise ValueError("Vectorizer must be fitted before similarity. Call fit() first.")

        vectors = self._vectorizer.transform([text1, text2])
        sim = cosine_similarity(vectors[0:1], vectors[1:2])
        return float(sim[0][0])

    def batch_similarity(self, query: str, documents: list[str]) -> list[float]:
        """Compute similarity between query and multiple documents.

        Args:
            query: Query text.
            documents: List of documents to compare against.

        Returns:
            List of similarity scores for each document.

        Raises:
            ValueError: If vectorizer has not been fitted.
        """
        if not self._is_fitted:
            raise ValueError("Vectorizer must be fitted before batch_similarity. Call fit() first.")

        query_vector = self._vectorizer.transform([query])
        doc_vectors = self._vectorizer.transform(documents)
        similarities = cosine_similarity(query_vector, doc_vectors)
        return similarities[0].tolist()

    @property
    def vocabulary_size(self) -> int:
        """Get actual vocabulary size after fitting."""
        if not self._is_fitted:
            return 0
        return len(self._vectorizer.vocabulary_)

    @property
    def is_fitted(self) -> bool:
        """Check if vectorizer has been fitted."""
        return self._is_fitted


__all__ = ["TFIDFScorer"]
