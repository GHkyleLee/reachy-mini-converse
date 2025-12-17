"""Robot controller for coordinating robot actions."""

import logging
from typing import Optional, List

from .mock import MockReachyMini
from .emotions import EmotionExecutor, EMOTION_BEHAVIORS

logger = logging.getLogger(__name__)


class RobotController:
    """High-level robot controller."""

    def __init__(self, simulation_mode: bool = True):
        """Initialize robot controller.

        Args:
            simulation_mode: If True, use mock robot for simulation
        """
        self.simulation_mode = simulation_mode

        if simulation_mode:
            self.robot = MockReachyMini(on_action=self._on_robot_action)
        else:
            # TODO: Initialize actual Reachy Mini SDK
            logger.warning("Hardware mode not implemented, falling back to simulation")
            self.robot = MockReachyMini(on_action=self._on_robot_action)

        self.emotion_executor = EmotionExecutor(self.robot)
        self._action_callbacks: List[callable] = []

    def _on_robot_action(self, action: str, params: dict):
        """Handle robot action events.

        Args:
            action: Action name
            params: Action parameters
        """
        for callback in self._action_callbacks:
            try:
                callback(action, params)
            except Exception as e:
                logger.error(f"Error in action callback: {e}")

    def add_action_callback(self, callback: callable):
        """Add callback for robot actions.

        Args:
            callback: Callback function (action, params) -> None
        """
        self._action_callbacks.append(callback)

    def remove_action_callback(self, callback: callable):
        """Remove action callback.

        Args:
            callback: Callback to remove
        """
        if callback in self._action_callbacks:
            self._action_callbacks.remove(callback)

    async def express_emotion(self, emotion: str, intensity: float = 1.0):
        """Express an emotion through robot movement.

        Args:
            emotion: Emotion name
            intensity: Expression intensity (0 to 1)
        """
        await self.emotion_executor.execute_emotion(emotion, intensity)

    async def respond_to_user(self, emotion: str = "neutral"):
        """Perform standard user interaction response.

        Args:
            emotion: Current emotional context
        """
        # Small acknowledgment nod
        await self.robot.nod(count=1, speed=0.2)

    async def idle_behavior(self):
        """Perform idle behavior while waiting."""
        # Subtle movement to appear "alive"
        import random

        if random.random() < 0.3:
            await self.robot.move_head(
                yaw=random.uniform(-5, 5),
                pitch=random.uniform(-3, 3),
                duration=1.0,
            )

    async def attention_behavior(self, x: float = 0, y: float = 0):
        """Focus attention on a point.

        Args:
            x: Horizontal position (-1 to 1)
            y: Vertical position (-1 to 1)
        """
        await self.robot.look_at(x, y)

    async def greeting_behavior(self):
        """Perform greeting behavior."""
        await self.robot.nod(count=2, speed=0.3)
        await self.robot.wiggle_antenna(count=2)

    async def farewell_behavior(self):
        """Perform farewell behavior."""
        await self.robot.nod(count=1, speed=0.4)
        await self.robot.move_head(pitch=10, duration=0.5)  # Slight bow
        await self.robot.reset_position()

    async def listening_behavior(self):
        """Show that robot is listening."""
        # Slight head tilt to show attention
        await self.robot.tilt("right", angle=5, duration=0.3)

    async def thinking_behavior(self):
        """Show that robot is thinking/processing."""
        await self.robot.move_head(pitch=-5, yaw=10, duration=0.3)
        await self.robot.move_antenna(left=100, right=80)

    async def speaking_behavior(self):
        """Behavior while robot is speaking."""
        # Reset to forward-facing
        await self.robot.move_head(pitch=0, yaw=0, duration=0.3)

    async def reset(self):
        """Reset robot to neutral position."""
        await self.robot.reset_position()

    def get_voice_settings(self, emotion: str) -> tuple[float, float]:
        """Get voice settings adjusted for emotion.

        Args:
            emotion: Current emotion

        Returns:
            Tuple of (stability, similarity_boost)
        """
        return self.emotion_executor.get_voice_settings(emotion)

    def get_action_log(self) -> List[str]:
        """Get robot action log (for simulation mode).

        Returns:
            List of action log messages
        """
        if hasattr(self.robot, "get_action_log"):
            return self.robot.get_action_log()
        return []
