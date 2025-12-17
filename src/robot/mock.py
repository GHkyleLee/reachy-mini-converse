"""Mock Reachy Mini robot for simulation mode."""

import logging
from dataclasses import dataclass
from typing import Optional, Callable, Any
import asyncio

logger = logging.getLogger(__name__)


@dataclass
class HeadPosition:
    """Head position representation."""

    roll: float = 0.0  # Side tilt
    pitch: float = 0.0  # Up/down
    yaw: float = 0.0  # Left/right


@dataclass
class AntennaPosition:
    """Antenna position representation."""

    left: float = 0.0
    right: float = 0.0


class MockReachyMini:
    """Mock Reachy Mini robot for simulation without hardware.

    Simulates all robot behaviors by logging actions instead of
    controlling actual hardware.
    """

    def __init__(self, on_action: Optional[Callable[[str, Any], None]] = None):
        """Initialize mock robot.

        Args:
            on_action: Optional callback for action notifications
        """
        self.head = HeadPosition()
        self.antenna = AntennaPosition()
        self.is_connected = True
        self.on_action = on_action
        self._action_log: list[str] = []

    def _log_action(self, action: str, **kwargs):
        """Log an action.

        Args:
            action: Action name
            kwargs: Action parameters
        """
        msg = f"[MockRobot] {action}: {kwargs}"
        logger.info(msg)
        self._action_log.append(msg)

        if self.on_action:
            self.on_action(action, kwargs)

    async def move_head(
        self,
        roll: Optional[float] = None,
        pitch: Optional[float] = None,
        yaw: Optional[float] = None,
        duration: float = 0.5,
    ):
        """Move head to specified position.

        Args:
            roll: Side tilt angle (-45 to 45 degrees)
            pitch: Up/down angle (-45 to 45 degrees)
            yaw: Left/right angle (-45 to 45 degrees)
            duration: Movement duration in seconds
        """
        if roll is not None:
            self.head.roll = roll
        if pitch is not None:
            self.head.pitch = pitch
        if yaw is not None:
            self.head.yaw = yaw

        self._log_action(
            "move_head",
            roll=self.head.roll,
            pitch=self.head.pitch,
            yaw=self.head.yaw,
            duration=duration,
        )
        await asyncio.sleep(duration)

    async def move_antenna(
        self,
        left: Optional[float] = None,
        right: Optional[float] = None,
        duration: float = 0.3,
    ):
        """Move antenna to specified position.

        Args:
            left: Left antenna angle (0 to 180 degrees)
            right: Right antenna angle (0 to 180 degrees)
            duration: Movement duration in seconds
        """
        if left is not None:
            self.antenna.left = left
        if right is not None:
            self.antenna.right = right

        self._log_action(
            "move_antenna",
            left=self.antenna.left,
            right=self.antenna.right,
            duration=duration,
        )
        await asyncio.sleep(duration)

    async def nod(self, count: int = 2, speed: float = 0.3):
        """Perform nodding motion.

        Args:
            count: Number of nods
            speed: Speed of each nod
        """
        self._log_action("nod", count=count, speed=speed)
        for _ in range(count):
            await self.move_head(pitch=-15, duration=speed)
            await self.move_head(pitch=15, duration=speed)
        await self.move_head(pitch=0, duration=speed)

    async def shake(self, count: int = 2, speed: float = 0.3):
        """Perform head shake motion.

        Args:
            count: Number of shakes
            speed: Speed of each shake
        """
        self._log_action("shake", count=count, speed=speed)
        for _ in range(count):
            await self.move_head(yaw=-20, duration=speed)
            await self.move_head(yaw=20, duration=speed)
        await self.move_head(yaw=0, duration=speed)

    async def tilt(self, direction: str = "left", angle: float = 15, duration: float = 0.5):
        """Tilt head to one side.

        Args:
            direction: "left" or "right"
            angle: Tilt angle
            duration: Movement duration
        """
        roll = -angle if direction == "left" else angle
        self._log_action("tilt", direction=direction, angle=angle)
        await self.move_head(roll=roll, duration=duration)

    async def look_at(self, x: float, y: float, duration: float = 0.5):
        """Look at a point in 2D space.

        Args:
            x: Horizontal position (-1 to 1, left to right)
            y: Vertical position (-1 to 1, down to up)
            duration: Movement duration
        """
        yaw = x * 45
        pitch = y * 45
        self._log_action("look_at", x=x, y=y)
        await self.move_head(yaw=yaw, pitch=pitch, duration=duration)

    async def express_emotion(self, emotion: str, intensity: float = 1.0):
        """Express an emotion through movement.

        Args:
            emotion: Emotion name
            intensity: Expression intensity (0 to 1)
        """
        self._log_action("express_emotion", emotion=emotion, intensity=intensity)
        # Emotion-specific movements are handled by EmotionBehavior

    async def reset_position(self, duration: float = 0.5):
        """Reset to neutral position.

        Args:
            duration: Movement duration
        """
        self._log_action("reset_position")
        await self.move_head(roll=0, pitch=0, yaw=0, duration=duration)
        await self.move_antenna(left=90, right=90, duration=duration)

    async def wiggle_antenna(self, count: int = 2, speed: float = 0.2):
        """Wiggle antenna happily.

        Args:
            count: Number of wiggles
            speed: Speed of each wiggle
        """
        self._log_action("wiggle_antenna", count=count)
        for _ in range(count):
            await self.move_antenna(left=120, right=60, duration=speed)
            await self.move_antenna(left=60, right=120, duration=speed)
        await self.move_antenna(left=90, right=90, duration=speed)

    async def droop_antenna(self, duration: float = 0.5):
        """Droop antenna sadly.

        Args:
            duration: Movement duration
        """
        self._log_action("droop_antenna")
        await self.move_antenna(left=45, right=45, duration=duration)

    def get_action_log(self) -> list[str]:
        """Get list of all logged actions.

        Returns:
            List of action log messages
        """
        return self._action_log.copy()

    def clear_action_log(self):
        """Clear the action log."""
        self._action_log.clear()
