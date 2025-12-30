"""VADER sentiment analysis implementation.

VADER (Valence Aware Dictionary and sEntiment Reasoner) is a rule-based
sentiment analysis tool that is specifically attuned to sentiments expressed
in social media. It requires no training and handles emojis, slang, and
punctuation appropriately.

Sprint: 25
Origin: NLP techniques.pdf - "Rule-based sentiment - zero training required"
Reference: Hutto & Gilbert, "VADER: A Parsimonious Rule-based Model" (2014)
"""

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class VaderSentimentAnalyzer:
    """Rule-based sentiment analysis using VADER.

    VADER is specifically designed for social media text and handles:
    - Emojis and emoticons
    - Slang and abbreviations
    - CAPS for emphasis (AMAZING vs amazing)
    - Punctuation (great!!! vs great)
    - Negations ("not good" = negative)
    - Degree modifiers ("very good" > "good")

    Limitations:
    - English only
    - No context understanding
    - Rule-based (no learning)

    Example:
        >>> analyzer = VaderSentimentAnalyzer()
        >>> result = analyzer.analyze("This is AMAZING!!! :)")
        >>> print(result['sentiment'])  # 'positive'
        >>> print(result['confidence'])  # ~0.85
    """

    def __init__(self):
        """Initialize VADER sentiment analyzer."""
        self._analyzer = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> dict[str, any]:
        """Analyze sentiment of text.

        Args:
            text: Input text to analyze.

        Returns:
            Dictionary with:
                - 'sentiment': 'positive', 'negative', or 'neutral'
                - 'confidence': float between 0.0 and 1.0
                - 'scores': dict with 'positive', 'negative', 'neutral', 'compound'
        """
        if not text or not text.strip():
            return {
                "sentiment": "neutral",
                "confidence": 0.0,
                "scores": {
                    "positive": 0.0,
                    "negative": 0.0,
                    "neutral": 1.0,
                    "compound": 0.0,
                },
            }

        scores = self._analyzer.polarity_scores(text)
        compound = scores["compound"]

        # Classification based on compound score
        # Thresholds from VADER paper
        if compound >= 0.05:
            sentiment = "positive"
        elif compound <= -0.05:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        return {
            "sentiment": sentiment,
            "confidence": abs(compound),
            "scores": {
                "positive": scores["pos"],
                "negative": scores["neg"],
                "neutral": scores["neu"],
                "compound": compound,
            },
        }

    def is_negative(self, text: str, threshold: float = -0.3) -> bool:
        """Fast check for negative sentiment.

        Use this for quick filtering when you need to identify negative
        feedback or comments without the full analysis overhead.

        Args:
            text: Input text to check.
            threshold: Compound score threshold for negative classification.
                      Default -0.3 catches moderately to strongly negative text.

        Returns:
            True if compound score is at or below threshold.
        """
        if not text or not text.strip():
            return False

        scores = self._analyzer.polarity_scores(text)
        return scores["compound"] <= threshold

    def is_positive(self, text: str, threshold: float = 0.3) -> bool:
        """Fast check for positive sentiment.

        Args:
            text: Input text to check.
            threshold: Compound score threshold for positive classification.

        Returns:
            True if compound score is at or above threshold.
        """
        if not text or not text.strip():
            return False

        scores = self._analyzer.polarity_scores(text)
        return scores["compound"] >= threshold

    def get_compound_score(self, text: str) -> float:
        """Get just the compound score.

        The compound score is a normalized weighted composite score
        ranging from -1 (most negative) to +1 (most positive).

        Args:
            text: Input text to analyze.

        Returns:
            Compound score between -1.0 and 1.0.
        """
        if not text or not text.strip():
            return 0.0

        scores = self._analyzer.polarity_scores(text)
        return scores["compound"]

    def batch_analyze(self, texts: list[str]) -> list[dict[str, any]]:
        """Analyze sentiment for multiple texts.

        Args:
            texts: List of texts to analyze.

        Returns:
            List of sentiment analysis results.
        """
        return [self.analyze(text) for text in texts]


__all__ = ["VaderSentimentAnalyzer"]
