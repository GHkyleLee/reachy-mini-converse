"""Combined emotion analysis from face and text."""

import logging
from enum import Enum
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class Emotion(Enum):
    """Emotion types."""

    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    SURPRISED = "surprised"
    NEUTRAL = "neutral"
    FEARFUL = "fearful"
    DISGUSTED = "disgusted"


@dataclass
class EmotionResult:
    """Combined emotion analysis result."""

    final_emotion: Emotion
    face_emotion: Optional[Emotion] = None
    text_emotion: Optional[Emotion] = None
    confidence: float = 1.0


class CombinedEmotionAnalyzer:
    """Combine face and text emotion analysis."""

    # Priority weights for emotion combination
    EMOTION_PRIORITY = {
        Emotion.ANGRY: 5,  # High priority - safety consideration
        Emotion.FEARFUL: 4,
        Emotion.SAD: 3,
        Emotion.SURPRISED: 2,
        Emotion.HAPPY: 1,
        Emotion.DISGUSTED: 1,
        Emotion.NEUTRAL: 0,
    }

    def __init__(
        self,
        face_analyzer: "FaceEmotionAnalyzer" = None,
        text_analyzer: "TextEmotionAnalyzer" = None,
        face_weight: float = 0.6,
        text_weight: float = 0.4,
    ):
        """Initialize combined analyzer.

        Args:
            face_analyzer: Face emotion analyzer instance
            text_analyzer: Text emotion analyzer instance
            face_weight: Weight for face emotion (default 0.6)
            text_weight: Weight for text emotion (default 0.4)
        """
        self.face_analyzer = face_analyzer
        self.text_analyzer = text_analyzer
        self.face_weight = face_weight
        self.text_weight = text_weight

    async def analyze(
        self,
        image: Optional[np.ndarray] = None,
        text: Optional[str] = None,
    ) -> EmotionResult:
        """Analyze emotion from face and/or text.

        Args:
            image: Optional RGB image as numpy array
            text: Optional text to analyze

        Returns:
            Combined emotion result
        """
        face_emotion = None
        text_emotion = None

        # Analyze face if image provided
        if image is not None and self.face_analyzer:
            face_emotion = await self.face_analyzer.analyze(image)

        # Analyze text if provided
        if text and self.text_analyzer:
            text_emotion = await self.text_analyzer.analyze(text)

        # Combine emotions
        final_emotion = self._combine_emotions(face_emotion, text_emotion)

        return EmotionResult(
            final_emotion=final_emotion,
            face_emotion=face_emotion,
            text_emotion=text_emotion,
            confidence=self._calculate_confidence(face_emotion, text_emotion),
        )

    def _combine_emotions(
        self,
        face_emotion: Optional[Emotion],
        text_emotion: Optional[Emotion],
    ) -> Emotion:
        """Combine face and text emotions into final emotion.

        Args:
            face_emotion: Emotion from face analysis
            text_emotion: Emotion from text analysis

        Returns:
            Combined final emotion
        """
        # If only one source available, use it
        if face_emotion is None and text_emotion is None:
            return Emotion.NEUTRAL
        if face_emotion is None:
            return text_emotion
        if text_emotion is None:
            return face_emotion

        # If both agree, high confidence
        if face_emotion == text_emotion:
            return face_emotion

        # If one is neutral, use the other
        if face_emotion == Emotion.NEUTRAL:
            return text_emotion
        if text_emotion == Emotion.NEUTRAL:
            return face_emotion

        # Use priority-based selection for conflicting emotions
        face_priority = self.EMOTION_PRIORITY.get(face_emotion, 0)
        text_priority = self.EMOTION_PRIORITY.get(text_emotion, 0)

        # Weight the priorities
        face_score = face_priority * self.face_weight
        text_score = text_priority * self.text_weight

        if face_score >= text_score:
            return face_emotion
        return text_emotion

    def _calculate_confidence(
        self,
        face_emotion: Optional[Emotion],
        text_emotion: Optional[Emotion],
    ) -> float:
        """Calculate confidence in the emotion result.

        Args:
            face_emotion: Emotion from face analysis
            text_emotion: Emotion from text analysis

        Returns:
            Confidence score between 0 and 1
        """
        if face_emotion is None and text_emotion is None:
            return 0.5  # Default low confidence

        if face_emotion is None or text_emotion is None:
            return 0.7  # Single source

        if face_emotion == text_emotion:
            return 1.0  # Both agree

        # One is neutral
        if face_emotion == Emotion.NEUTRAL or text_emotion == Emotion.NEUTRAL:
            return 0.8

        # Conflicting emotions
        return 0.6
