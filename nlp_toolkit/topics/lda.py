"""LDA topic modeling implementation.

LDA (Latent Dirichlet Allocation) is a generative probabilistic model for
discovering abstract topics in a collection of documents. It's fully
unsupervised and produces interpretable topics.

Sprint: 25
Origin: NLP techniques.pdf - "The OG topic modeling algorithm"
Reference: Blei et al., "Latent Dirichlet Allocation" (2003)
"""

import logging
from gensim import corpora
from gensim.models import LdaModel
from gensim.models.coherencemodel import CoherenceModel


# Suppress gensim logging
logging.getLogger("gensim").setLevel(logging.WARNING)


class LDATopicModeler:
    """LDA-based topic modeling for knowledge discovery.

    LDA discovers latent topics in a document collection. Each topic is
    represented as a distribution over words, making topics interpretable.

    Key concepts:
    - Topics: Probability distributions over words
    - Documents: Probability distributions over topics
    - Coherence: Measure of topic quality (higher is better)

    Example:
        >>> modeler = LDATopicModeler(num_topics=5)
        >>> docs = [["machine", "learning", "ai"], ["deep", "learning", "neural"]]
        >>> topics = modeler.train(docs)
        >>> print(topics)  # {0: ["learning", "machine", ...], ...}
        >>> print(modeler.get_coherence_score())  # ~0.5
    """

    def __init__(self, num_topics: int = 10, passes: int = 15, random_state: int = 42):
        """Initialize LDA topic modeler.

        Args:
            num_topics: Number of topics to discover.
            passes: Number of passes through the corpus during training.
                   More passes = better model but slower training.
            random_state: Random seed for reproducibility.
        """
        self.num_topics = num_topics
        self.passes = passes
        self.random_state = random_state

        self._dictionary: corpora.Dictionary | None = None
        self._model: LdaModel | None = None
        self._texts: list[list[str]] | None = None
        self._corpus = None

    def train(self, documents: list[list[str]]) -> dict[int, list[str]]:
        """Train LDA model on tokenized documents.

        Args:
            documents: List of tokenized documents. Each document is a list
                      of tokens (words). Preprocessing (lowercasing, stopword
                      removal, stemming) should be done before calling this.

        Returns:
            Dictionary mapping topic_id to list of top words for that topic.

        Raises:
            ValueError: If documents is empty or contains only empty documents.
        """
        if not documents:
            raise ValueError("Documents list cannot be empty")

        # Filter out empty documents
        valid_docs = [doc for doc in documents if doc]
        if not valid_docs:
            raise ValueError("All documents are empty after filtering")

        self._texts = valid_docs

        # Create dictionary (word -> id mapping)
        self._dictionary = corpora.Dictionary(valid_docs)

        # Filter extremes: remove words that appear in less than 2 docs
        # or more than 50% of docs
        if len(valid_docs) > 5:
            self._dictionary.filter_extremes(no_below=2, no_above=0.5)

        # Convert to bag-of-words corpus
        self._corpus = [self._dictionary.doc2bow(doc) for doc in valid_docs]

        # Train LDA model
        self._model = LdaModel(
            corpus=self._corpus,
            id2word=self._dictionary,
            num_topics=self.num_topics,
            passes=self.passes,
            random_state=self.random_state,
            alpha="auto",
            eta="auto",
        )

        return self.get_topics()

    def get_topics(self, num_words: int = 10) -> dict[int, list[str]]:
        """Get topic word lists.

        Args:
            num_words: Number of top words per topic to return.

        Returns:
            Dictionary mapping topic_id to list of top words.
            Empty dict if model not trained.
        """
        if self._model is None:
            return {}

        topics = {}
        for topic_id in range(self.num_topics):
            topic_words = self._model.show_topic(topic_id, num_words)
            topics[topic_id] = [word for word, _ in topic_words]

        return topics

    def get_topic_words_with_weights(self, topic_id: int, num_words: int = 10) -> list[tuple[str, float]]:
        """Get words and their weights for a specific topic.

        Args:
            topic_id: Topic index (0 to num_topics-1).
            num_words: Number of top words to return.

        Returns:
            List of (word, weight) tuples.

        Raises:
            ValueError: If model not trained or topic_id out of range.
        """
        if self._model is None:
            raise ValueError("Model not trained. Call train() first.")

        if topic_id < 0 or topic_id >= self.num_topics:
            raise ValueError(f"topic_id must be between 0 and {self.num_topics - 1}")

        return self._model.show_topic(topic_id, num_words)

    def get_coherence_score(self) -> float:
        """Calculate topic coherence score (c_v metric).

        The c_v coherence measure uses normalized pointwise mutual information
        (NPMI) and cosine similarity. Higher scores indicate more coherent,
        interpretable topics.

        Typical ranges:
        - < 0.3: Poor topics
        - 0.3 - 0.5: Acceptable topics
        - > 0.5: Good topics
        - > 0.7: Excellent topics

        Returns:
            Coherence score. 0.0 if model not trained.
        """
        if self._model is None or self._texts is None or self._dictionary is None:
            return 0.0

        try:
            coherence_model = CoherenceModel(
                model=self._model,
                texts=self._texts,
                dictionary=self._dictionary,
                coherence="c_v",
            )
            return coherence_model.get_coherence()
        except Exception:
            # Coherence calculation can fail with very small corpora
            return 0.0

    def get_document_topics(self, document: list[str], min_probability: float = 0.0) -> list[tuple[int, float]]:
        """Get topic distribution for a document.

        Args:
            document: Tokenized document (list of words).
            min_probability: Minimum probability threshold for including a topic.

        Returns:
            List of (topic_id, probability) tuples.

        Raises:
            ValueError: If model not trained.
        """
        if self._model is None or self._dictionary is None:
            raise ValueError("Model not trained. Call train() first.")

        bow = self._dictionary.doc2bow(document)
        return self._model.get_document_topics(bow, minimum_probability=min_probability)

    @property
    def is_trained(self) -> bool:
        """Check if model has been trained."""
        return self._model is not None

    @property
    def vocabulary_size(self) -> int:
        """Get vocabulary size after training."""
        if self._dictionary is None:
            return 0
        return len(self._dictionary)


__all__ = ["LDATopicModeler"]
