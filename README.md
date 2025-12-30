# NLP Toolkit

Classical NLP techniques for RAG systems: BM25, TF-IDF, VADER Sentiment, LDA Topic Modeling.

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This package provides classical NLP techniques that complement LLM-based approaches with:

- **Lower cost**: No API calls for basic text operations
- **Faster inference**: Millisecond-level processing
- **Easier debugging**: Interpretable, deterministic algorithms

> "Before reaching for GPT, ask: Can Regex solve this? Will TF-IDF + Logistic Regression work? Is BM25 enough for my search?"

## Installation

```bash
pip install nlp-toolkit @ git+https://github.com/arbgjr/nlp-toolkit.git@main
```

## Quick Start

```python
from nlp_toolkit import BM25Ranker, TFIDFScorer, VaderSentimentAnalyzer, LDATopicModeler

# BM25 Lexical Search
ranker = BM25Ranker()
ranker.index(["machine learning is great", "deep learning rocks", "NLP is fun"])
results = ranker.search("machine learning", top_k=2)
# [("0", 0.89), ("1", 0.32)]

# TF-IDF Keyword Extraction
scorer = TFIDFScorer()
scorer.fit(["machine learning", "deep learning", "natural language"])
keywords = scorer.extract("machine learning algorithms", top_k=3)
# [("machine", 0.71), ("learning", 0.71), ("algorithms", 0.0)]

# VADER Sentiment Analysis
analyzer = VaderSentimentAnalyzer()
result = analyzer.analyze("This is absolutely amazing!")
# {'sentiment': 'positive', 'confidence': 0.75, 'scores': {...}}

# Fast negative check
if analyzer.is_negative("This is terrible", threshold=-0.3):
    print("Negative feedback detected!")

# LDA Topic Modeling
modeler = LDATopicModeler(num_topics=3)
docs = [["machine", "learning"], ["deep", "neural"], ["text", "nlp"]]
topics = modeler.train(docs)
# {0: ["learning", "machine", ...], 1: ["neural", "deep", ...], ...}
print(f"Coherence: {modeler.get_coherence_score():.2f}")
```

## Modules

### BM25 Ranking

BM25 (Best Matching 25) is the algorithm behind Elasticsearch's default scorer. It provides better lexical search than simple TF-IDF.

```python
from nlp_toolkit import BM25Ranker

ranker = BM25Ranker(k1=1.5, b=0.75)  # Okapi BM25 defaults
ranker.index(documents, doc_ids=["doc1", "doc2", ...])
results = ranker.search("query", top_k=10)
```

**Parameters:**
- `k1`: Term frequency saturation (default: 1.5)
- `b`: Document length normalization (default: 0.75)

### TF-IDF Scoring

TF-IDF downweights common words and highlights unique terms. Great for keyword extraction and document similarity.

```python
from nlp_toolkit import TFIDFScorer, KeywordExtractor

# Low-level scorer
scorer = TFIDFScorer(max_features=10000)
scorer.fit(corpus)
keywords = scorer.extract("some text", top_k=5)
similarity = scorer.similarity("text1", "text2")

# High-level extractor (with bigrams)
extractor = KeywordExtractor(ngram_range=(1, 2))
extractor.fit(corpus)
keywords = extractor.extract("machine learning", top_k=10)
```

### VADER Sentiment

Rule-based sentiment analysis that handles social media text, emojis, and emphasis. Zero training required.

```python
from nlp_toolkit import VaderSentimentAnalyzer

analyzer = VaderSentimentAnalyzer()

# Full analysis
result = analyzer.analyze("This is AMAZING!!! :)")
# {'sentiment': 'positive', 'confidence': 0.85, 'scores': {...}}

# Fast checks
analyzer.is_negative("terrible", threshold=-0.3)  # True
analyzer.is_positive("great!", threshold=0.3)     # True
analyzer.get_compound_score("text")               # -1.0 to 1.0

# Batch processing
results = analyzer.batch_analyze(["good", "bad", "neutral"])
```

### LDA Topic Modeling

Latent Dirichlet Allocation for automatic topic discovery. Unsupervised and interpretable.

```python
from nlp_toolkit import LDATopicModeler

modeler = LDATopicModeler(num_topics=10)

# Train on tokenized documents
tokenized_docs = [["word1", "word2"], ["word3", "word4"], ...]
topics = modeler.train(tokenized_docs)

# Get topic words
topics = modeler.get_topics(num_words=10)
# {0: ["word1", "word2", ...], 1: [...], ...}

# Quality check
coherence = modeler.get_coherence_score()
# > 0.5 is good, > 0.7 is excellent

# Document topics
doc_topics = modeler.get_document_topics(["word1", "word2"])
```

## Performance

| Operation | Typical Latency |
|-----------|-----------------|
| BM25 index (10k docs) | < 100ms |
| BM25 search | < 50ms |
| TF-IDF extract | < 50ms |
| VADER analyze | < 10ms |
| LDA train | Seconds to minutes |

## Integration

This package follows protocol-based design for easy integration:

```python
from nlp_toolkit import LexicalRanker, SentimentAnalyzer

def search(ranker: LexicalRanker, query: str):
    return ranker.search(query, top_k=10)

def analyze_feedback(analyzer: SentimentAnalyzer, text: str):
    return analyzer.analyze(text)
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run with coverage
pytest --cov=nlp_toolkit --cov-report=term-missing

# Lint
ruff check nlp_toolkit/ tests/
ruff format nlp_toolkit/ tests/
```

## References

- BM25: Robertson et al., "The Probabilistic Relevance Framework" (2009)
- TF-IDF: Salton & McGill, "Introduction to Modern Information Retrieval" (1983)
- VADER: Hutto & Gilbert, "VADER: A Parsimonious Rule-based Model" (2014)
- LDA: Blei et al., "Latent Dirichlet Allocation" (2003)

## License

MIT License - see [LICENSE](LICENSE) for details.

---

**Sprint**: 25 | **Origin**: "10 Basic NLP Before LLM techniques"
