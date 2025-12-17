"""Text emotion analysis using GPT-4."""

import logging
from typing import Optional

from openai import AsyncOpenAI

from .combined import Emotion

logger = logging.getLogger(__name__)


class TextEmotionAnalyzer:
    """Analyze emotions from text using GPT-4."""

    SYSTEM_PROMPT = """You are an emotion analyzer. Analyze the emotional tone of the given text and identify the primary emotion.

Respond with ONLY one of these emotions (exactly as written):
- happy
- sad
- angry
- surprised
- neutral
- fearful
- disgusted

Base your analysis on:
- Word choice and vocabulary
- Sentence structure and punctuation
- Overall tone and context
- Emotional indicators (exclamation marks, caps, etc.)

If the text is emotionally neutral or you cannot determine the emotion, respond with "neutral".
Do not include any other text or explanation."""

    def __init__(self, openai_client: AsyncOpenAI):
        """Initialize with OpenAI client.

        Args:
            openai_client: Async OpenAI client instance
        """
        self.client = openai_client

    async def analyze(self, text: str) -> Emotion:
        """Analyze emotion from text.

        Args:
            text: Text to analyze

        Returns:
            Detected emotion
        """
        if not text or not text.strip():
            return Emotion.NEUTRAL

        try:
            response = await self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": self.SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": f"Analyze the emotion in this text: {text}",
                    },
                ],
                max_tokens=20,
                temperature=0,
            )

            emotion_text = response.choices[0].message.content.strip().lower()
            return self._parse_emotion(emotion_text)

        except Exception as e:
            logger.error(f"Error analyzing text emotion: {e}")
            return Emotion.NEUTRAL

    def _parse_emotion(self, text: str) -> Emotion:
        """Parse emotion text to Emotion enum.

        Args:
            text: Emotion text from GPT response

        Returns:
            Corresponding Emotion enum value
        """
        emotion_map = {
            "happy": Emotion.HAPPY,
            "sad": Emotion.SAD,
            "angry": Emotion.ANGRY,
            "surprised": Emotion.SURPRISED,
            "neutral": Emotion.NEUTRAL,
            "fearful": Emotion.FEARFUL,
            "disgusted": Emotion.DISGUSTED,
        }
        return emotion_map.get(text, Emotion.NEUTRAL)
