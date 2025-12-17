"""Tests for emotion module."""

import pytest
from src.emotion import Emotion, EmotionResult, CombinedEmotionAnalyzer


class TestEmotion:
    """Tests for Emotion enum."""

    def test_emotion_values(self):
        """Test emotion enum values."""
        assert Emotion.HAPPY.value == "happy"
        assert Emotion.SAD.value == "sad"
        assert Emotion.ANGRY.value == "angry"
        assert Emotion.NEUTRAL.value == "neutral"


class TestEmotionResult:
    """Tests for EmotionResult dataclass."""

    def test_emotion_result_creation(self):
        """Test EmotionResult creation."""
        result = EmotionResult(
            final_emotion=Emotion.HAPPY,
            face_emotion=Emotion.HAPPY,
            text_emotion=Emotion.NEUTRAL,
            confidence=0.8,
        )
        assert result.final_emotion == Emotion.HAPPY
        assert result.confidence == 0.8


class TestCombinedEmotionAnalyzer:
    """Tests for CombinedEmotionAnalyzer."""

    @pytest.fixture
    def analyzer(self):
        """Create analyzer without actual API clients."""
        return CombinedEmotionAnalyzer(
            face_analyzer=None,
            text_analyzer=None,
        )

    def test_combine_same_emotions(self, analyzer):
        """Test combining same emotions."""
        result = analyzer._combine_emotions(Emotion.HAPPY, Emotion.HAPPY)
        assert result == Emotion.HAPPY

    def test_combine_neutral_with_other(self, analyzer):
        """Test combining neutral with another emotion."""
        result = analyzer._combine_emotions(Emotion.NEUTRAL, Emotion.SAD)
        assert result == Emotion.SAD

        result = analyzer._combine_emotions(Emotion.HAPPY, Emotion.NEUTRAL)
        assert result == Emotion.HAPPY

    def test_combine_none_emotions(self, analyzer):
        """Test combining with None values."""
        result = analyzer._combine_emotions(None, None)
        assert result == Emotion.NEUTRAL

        result = analyzer._combine_emotions(Emotion.HAPPY, None)
        assert result == Emotion.HAPPY

    def test_confidence_calculation(self, analyzer):
        """Test confidence calculation."""
        # Both agree
        conf = analyzer._calculate_confidence(Emotion.HAPPY, Emotion.HAPPY)
        assert conf == 1.0

        # Single source
        conf = analyzer._calculate_confidence(Emotion.HAPPY, None)
        assert conf == 0.7

        # Conflicting
        conf = analyzer._calculate_confidence(Emotion.HAPPY, Emotion.SAD)
        assert conf == 0.6
