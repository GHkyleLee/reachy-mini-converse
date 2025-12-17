"""Emotion-based robot behaviors."""

import logging
from dataclasses import dataclass
from typing import List, Callable, Awaitable, Any

logger = logging.getLogger(__name__)


@dataclass
class EmotionBehavior:
    """Definition of robot behavior for an emotion."""

    emotion: str
    description: str
    voice_stability: float
    voice_similarity: float
    actions: List[str]  # List of action method names to execute


# Predefined emotion behaviors
EMOTION_BEHAVIORS = {
    "happy": EmotionBehavior(
        emotion="happy",
        description="Expressive and energetic movements",
        voice_stability=0.4,
        voice_similarity=0.8,
        actions=["nod", "wiggle_antenna"],
    ),
    "sad": EmotionBehavior(
        emotion="sad",
        description="Slow, droopy movements",
        voice_stability=0.7,
        voice_similarity=0.6,
        actions=["tilt_left", "droop_antenna"],
    ),
    "angry": EmotionBehavior(
        emotion="angry",
        description="Tense, controlled movements",
        voice_stability=0.3,
        voice_similarity=0.9,
        actions=["shake", "alert_antenna"],
    ),
    "surprised": EmotionBehavior(
        emotion="surprised",
        description="Quick, alert movements",
        voice_stability=0.3,
        voice_similarity=0.7,
        actions=["look_up", "perk_antenna"],
    ),
    "fearful": EmotionBehavior(
        emotion="fearful",
        description="Retreating, cautious movements",
        voice_stability=0.5,
        voice_similarity=0.6,
        actions=["tilt_right", "droop_antenna"],
    ),
    "disgusted": EmotionBehavior(
        emotion="disgusted",
        description="Aversive movements",
        voice_stability=0.6,
        voice_similarity=0.7,
        actions=["look_away", "droop_antenna"],
    ),
    "neutral": EmotionBehavior(
        emotion="neutral",
        description="Calm, neutral posture",
        voice_stability=0.5,
        voice_similarity=0.75,
        actions=["reset_position"],
    ),
}


class EmotionExecutor:
    """Execute emotion-based robot behaviors."""

    def __init__(self, robot: "MockReachyMini"):
        """Initialize with robot instance.

        Args:
            robot: Robot instance to control
        """
        self.robot = robot

    async def execute_emotion(self, emotion: str, intensity: float = 1.0):
        """Execute behavior for an emotion.

        Args:
            emotion: Emotion name
            intensity: Expression intensity (0 to 1)
        """
        behavior = EMOTION_BEHAVIORS.get(emotion, EMOTION_BEHAVIORS["neutral"])

        logger.info(f"Executing emotion behavior: {emotion} (intensity: {intensity})")

        for action_name in behavior.actions:
            await self._execute_action(action_name, intensity)

    async def _execute_action(self, action_name: str, intensity: float):
        """Execute a single action.

        Args:
            action_name: Name of the action to execute
            intensity: Action intensity
        """
        # Map action names to robot methods
        action_map = {
            "nod": lambda: self.robot.nod(count=int(2 * intensity)),
            "shake": lambda: self.robot.shake(count=int(2 * intensity)),
            "wiggle_antenna": lambda: self.robot.wiggle_antenna(count=int(2 * intensity)),
            "droop_antenna": lambda: self.robot.droop_antenna(),
            "tilt_left": lambda: self.robot.tilt("left", angle=15 * intensity),
            "tilt_right": lambda: self.robot.tilt("right", angle=15 * intensity),
            "look_up": lambda: self.robot.move_head(pitch=-20 * intensity),
            "look_away": lambda: self.robot.move_head(yaw=30 * intensity),
            "reset_position": lambda: self.robot.reset_position(),
            "alert_antenna": lambda: self.robot.move_antenna(left=135, right=135),
            "perk_antenna": lambda: self.robot.move_antenna(left=120, right=120),
        }

        action_func = action_map.get(action_name)
        if action_func:
            await action_func()
        else:
            logger.warning(f"Unknown action: {action_name}")

    def get_voice_settings(self, emotion: str) -> tuple[float, float]:
        """Get voice settings for an emotion.

        Args:
            emotion: Emotion name

        Returns:
            Tuple of (stability, similarity_boost)
        """
        behavior = EMOTION_BEHAVIORS.get(emotion, EMOTION_BEHAVIORS["neutral"])
        return behavior.voice_stability, behavior.voice_similarity
