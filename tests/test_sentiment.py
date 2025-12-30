"""Unit tests for VADER sentiment module.

Sprint: 25
"""

import pytest
from nlp_toolkit.sentiment import VaderSentimentAnalyzer


class TestVaderSentimentAnalyzer:
    """Tests for VaderSentimentAnalyzer class."""

    @pytest.fixture
    def analyzer(self):
        """Create analyzer instance."""
        return VaderSentimentAnalyzer()

    def test_analyze_positive(self, analyzer):
        """Test positive sentiment detection."""
        result = analyzer.analyze("This is absolutely amazing and wonderful!")

        assert result["sentiment"] == "positive"
        assert result["confidence"] > 0.5
        assert result["scores"]["compound"] > 0
        assert result["scores"]["positive"] > 0

    def test_analyze_negative(self, analyzer):
        """Test negative sentiment detection."""
        result = analyzer.analyze("This is terrible and awful!")

        assert result["sentiment"] == "negative"
        assert result["confidence"] > 0.5
        assert result["scores"]["compound"] < 0
        assert result["scores"]["negative"] > 0

    def test_analyze_neutral(self, analyzer):
        """Test neutral sentiment detection."""
        result = analyzer.analyze("The sky is blue.")

        assert result["sentiment"] == "neutral"
        assert -0.1 <= result["scores"]["compound"] <= 0.1

    def test_analyze_empty(self, analyzer):
        """Test empty text returns neutral."""
        result = analyzer.analyze("")

        assert result["sentiment"] == "neutral"
        assert result["confidence"] == 0.0
        assert result["scores"]["compound"] == 0.0

    def test_analyze_whitespace(self, analyzer):
        """Test whitespace-only text returns neutral."""
        result = analyzer.analyze("   ")

        assert result["sentiment"] == "neutral"
        assert result["confidence"] == 0.0

    def test_analyze_emojis(self, analyzer):
        """Test emoji handling."""
        result = analyzer.analyze("Great job! :) :D")

        assert result["sentiment"] == "positive"
        assert result["scores"]["compound"] > 0

    def test_analyze_caps_emphasis(self, analyzer):
        """Test CAPS handling for emphasis."""
        result1 = analyzer.analyze("This is great")
        result2 = analyzer.analyze("This is GREAT")

        # CAPS should increase intensity
        assert result2["scores"]["compound"] >= result1["scores"]["compound"]

    def test_analyze_punctuation(self, analyzer):
        """Test punctuation handling."""
        result1 = analyzer.analyze("This is great")
        result2 = analyzer.analyze("This is great!!!")

        # Exclamation points should increase intensity
        assert result2["scores"]["compound"] >= result1["scores"]["compound"]

    def test_analyze_negation(self, analyzer):
        """Test negation handling."""
        result = analyzer.analyze("This is not good")

        # "not good" should be negative
        assert result["scores"]["compound"] < 0

    def test_is_negative_true(self, analyzer):
        """Test is_negative returns True for negative text."""
        assert analyzer.is_negative("This is terrible and awful!")
        assert analyzer.is_negative("I hate this so much")

    def test_is_negative_false(self, analyzer):
        """Test is_negative returns False for non-negative text."""
        assert not analyzer.is_negative("This is great!")
        assert not analyzer.is_negative("The weather is nice")

    def test_is_negative_empty(self, analyzer):
        """Test is_negative returns False for empty text."""
        assert not analyzer.is_negative("")
        assert not analyzer.is_negative("   ")

    def test_is_negative_threshold(self, analyzer):
        """Test is_negative with custom threshold."""
        text = "This is somewhat bad"
        # With lenient threshold
        assert analyzer.is_negative(text, threshold=-0.1)
        # With strict threshold
        assert not analyzer.is_negative(text, threshold=-0.9)

    def test_is_positive(self, analyzer):
        """Test is_positive method."""
        assert analyzer.is_positive("This is amazing!")
        assert not analyzer.is_positive("This is terrible")
        assert not analyzer.is_positive("")

    def test_get_compound_score(self, analyzer):
        """Test get_compound_score method."""
        score = analyzer.get_compound_score("This is great!")

        assert isinstance(score, float)
        assert -1 <= score <= 1
        assert score > 0  # Positive text

    def test_get_compound_score_empty(self, analyzer):
        """Test get_compound_score with empty text."""
        score = analyzer.get_compound_score("")

        assert score == 0.0

    def test_batch_analyze(self, analyzer):
        """Test batch analysis."""
        texts = [
            "This is great!",
            "This is terrible",
            "The sky is blue",
        ]

        results = analyzer.batch_analyze(texts)

        assert len(results) == 3
        assert results[0]["sentiment"] == "positive"
        assert results[1]["sentiment"] == "negative"
        assert results[2]["sentiment"] == "neutral"

    def test_result_structure(self, analyzer):
        """Test result dictionary structure."""
        result = analyzer.analyze("test")

        assert "sentiment" in result
        assert "confidence" in result
        assert "scores" in result
        assert "positive" in result["scores"]
        assert "negative" in result["scores"]
        assert "neutral" in result["scores"]
        assert "compound" in result["scores"]


class TestVaderPerformance:
    """Performance tests for VaderSentimentAnalyzer."""

    @pytest.mark.performance
    def test_analysis_performance(self):
        """Test analysis performance."""
        import time

        analyzer = VaderSentimentAnalyzer()

        start = time.time()
        for _ in range(1000):
            analyzer.analyze("This is a test sentence for performance testing.")
        elapsed = time.time() - start

        # 1000 analyses should complete in under 1 second
        assert elapsed < 1.0
        # Average per analysis should be under 10ms
        assert (elapsed / 1000) * 1000 < 10  # ms
