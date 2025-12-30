"""BM25 ranking implementation.

BM25 (Best Matching 25) is the algorithm behind Elasticsearch's default scorer.
It handles document length normalization smartly and outperforms TF-IDF for
search and retrieval tasks.

Sprint: 25
Origin: NLP techniques.pdf - "The algorithm behind Elasticsearch's default scorer"
Reference: Robertson et al., "The Probabilistic Relevance Framework" (2009)
"""

import numpy as np
from rank_bm25 import BM25Okapi


class BM25Ranker:
    """BM25 ranking for lexical search component.

    BM25 is TF-IDF's evolved form for ranking. It handles document length
    normalization and is the industry standard for baseline retrieval.

    Attributes:
        k1: Term frequency saturation parameter (default: 1.5).
        b: Document length normalization parameter (default: 0.75).

    Example:
        >>> ranker = BM25Ranker(k1=1.5, b=0.75)
        >>> ranker.index(["doc one", "doc two", "doc three"])
        >>> results = ranker.search("one", top_k=2)
        >>> print(results)  # [("0", 0.693), ...]
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """Initialize BM25 ranker.

        Args:
            k1: Term frequency saturation parameter. Higher values give more
                weight to term frequency. Typical range: 1.2-2.0.
            b: Document length normalization. 0 means no normalization,
               1 means full normalization. Typical value: 0.75.
        """
        self.k1 = k1
        self.b = b
        self._bm25: BM25Okapi | None = None
        self._corpus: list[str] = []
        self._document_ids: list[str] = []
        self._tokenized_corpus: list[list[str]] = []

    def index(self, documents: list[str], doc_ids: list[str] | None = None) -> None:
        """Index documents for BM25 search.

        Args:
            documents: List of document texts to index.
            doc_ids: Optional list of document identifiers. If not provided,
                    string indices ("0", "1", ...) will be used.

        Raises:
            ValueError: If doc_ids length doesn't match documents length.
        """
        if not documents:
            self._bm25 = None
            self._corpus = []
            self._document_ids = []
            self._tokenized_corpus = []
            return

        if doc_ids is not None and len(doc_ids) != len(documents):
            raise ValueError(f"doc_ids length ({len(doc_ids)}) must match documents length ({len(documents)})")

        self._corpus = documents
        self._document_ids = doc_ids if doc_ids is not None else [str(i) for i in range(len(documents))]

        # Tokenize documents (simple whitespace tokenization with lowercase)
        self._tokenized_corpus = [self._tokenize(doc) for doc in documents]

        # Build BM25 index
        self._bm25 = BM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b)

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Search indexed documents and return ranked results.

        Args:
            query: Search query string.
            top_k: Maximum number of results to return.

        Returns:
            List of (doc_id, score) tuples sorted by BM25 score descending.
            Only returns documents with score > 0.
        """
        if self._bm25 is None or not self._corpus:
            return []

        # Tokenize query
        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        # Get BM25 scores
        scores = self._bm25.get_scores(tokenized_query)

        # Get top-k indices with positive scores
        positive_mask = scores > 0
        if not np.any(positive_mask):
            return []

        # Sort by score descending
        sorted_indices = np.argsort(scores)[::-1]

        # Filter to positive scores and limit to top_k
        results = []
        for idx in sorted_indices:
            if scores[idx] <= 0:
                break
            results.append((self._document_ids[idx], float(scores[idx])))
            if len(results) >= top_k:
                break

        return results

    def get_scores(self, query: str) -> list[float]:
        """Get BM25 scores for all documents.

        Args:
            query: Search query string.

        Returns:
            List of scores for each document in index order.
        """
        if self._bm25 is None or not self._corpus:
            return []

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return [0.0] * len(self._corpus)

        return self._bm25.get_scores(tokenized_query).tolist()

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text using simple whitespace tokenization.

        Args:
            text: Input text to tokenize.

        Returns:
            List of lowercase tokens.
        """
        return text.lower().split()

    @property
    def corpus_size(self) -> int:
        """Get number of indexed documents."""
        return len(self._corpus)

    @property
    def is_indexed(self) -> bool:
        """Check if documents have been indexed."""
        return self._bm25 is not None and len(self._corpus) > 0


__all__ = ["BM25Ranker"]
