"""NLP Toolkit: Classical NLP techniques for RAG systems.

This package provides classical NLP techniques that complement LLM-based
approaches with lower cost, faster inference, and easier debugging.

Sprint: 25
Origin: NLP techniques.pdf - "10 Basic NLP Before LLM techniques"

Modules:
    - bm25: BM25 lexical ranking (Elasticsearch's default scorer)
    - tfidf: TF-IDF scoring and keyword extraction
    - sentiment: VADER rule-based sentiment analysis
    - topics: LDA topic modeling

Key Insight:
    "Before reaching for GPT, ask: Can Regex solve this? Will TF-IDF +
    Logistic Regression work? Is BM25 enough for my search? Simple solutions
    = Lower cost, faster inference, easier debugging."

Example:
    >>> from nlp_toolkit import BM25Ranker, VaderSentimentAnalyzer
    >>>
    >>> # BM25 search
    >>> ranker = BM25Ranker()
    >>> ranker.index(["document one", "document two"])
    >>> results = ranker.search("one")
    >>>
    >>> # Sentiment analysis
    >>> analyzer = VaderSentimentAnalyzer()
    >>> result = analyzer.analyze("This is great!")
    >>> print(result['sentiment'])  # 'positive'
"""

from nlp_toolkit.bm25 import BM25Ranker
from nlp_toolkit.tfidf import TFIDFScorer, KeywordExtractor
from nlp_toolkit.sentiment import VaderSentimentAnalyzer
from nlp_toolkit.topics import LDATopicModeler
from nlp_toolkit.protocols import (
    LexicalRanker,
    KeywordExtractor as KeywordExtractorProtocol,
    DocumentSimilarity,
    SentimentAnalyzer,
    TopicModeler,
)

__version__ = "1.0.0"
__author__ = "Deep-Thought Team"

__all__ = [
    # Main classes
    "BM25Ranker",
    "TFIDFScorer",
    "KeywordExtractor",
    "VaderSentimentAnalyzer",
    "LDATopicModeler",
    # Protocols
    "LexicalRanker",
    "KeywordExtractorProtocol",
    "DocumentSimilarity",
    "SentimentAnalyzer",
    "TopicModeler",
    # Metadata
    "__version__",
    "__author__",
]
