"""Face emotion analysis using GPT-4 Vision."""

import base64
import logging
from io import BytesIO
from typing import Optional

import numpy as np
from openai import AsyncOpenAI
from PIL import Image

from .combined import Emotion

logger = logging.getLogger(__name__)


class FaceEmotionAnalyzer:
    """Analyze emotions from facial expressions using GPT-4 Vision."""

    SYSTEM_PROMPT = """You are an emotion analyzer. Analyze the facial expression in the image and identify the primary emotion.

Respond with ONLY one of these emotions (exactly as written):
- happy
- sad
- angry
- surprised
- neutral
- fearful
- disgusted

If you cannot detect a face or determine the emotion, respond with "neutral".
Do not include any other text or explanation."""

    def __init__(self, openai_client: AsyncOpenAI):
        """Initialize with OpenAI client.

        Args:
            openai_client: Async OpenAI client instance
        """
        self.client = openai_client

    async def analyze(self, image: np.ndarray) -> Emotion:
        """Analyze emotion from a face image.

        Args:
            image: RGB image as numpy array

        Returns:
            Detected emotion
        """
        try:
            # Convert numpy array to base64
            base64_image = self._image_to_base64(image)

            response = await self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "system",
                        "content": self.SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}",
                                    "detail": "low",
                                },
                            },
                            {
                                "type": "text",
                                "text": "What emotion is this person expressing?",
                            },
                        ],
                    },
                ],
                max_tokens=20,
                temperature=0,
            )

            emotion_text = response.choices[0].message.content.strip().lower()
            return self._parse_emotion(emotion_text)

        except Exception as e:
            logger.error(f"Error analyzing face emotion: {e}")
            return Emotion.NEUTRAL

    def _image_to_base64(self, image: np.ndarray) -> str:
        """Convert numpy image to base64 string.

        Args:
            image: RGB image as numpy array

        Returns:
            Base64 encoded JPEG image
        """
        pil_image = Image.fromarray(image)
        buffer = BytesIO()
        pil_image.save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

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
