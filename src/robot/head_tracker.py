"""Head tracking using face detection to follow user's face."""

import logging
import threading
import time
from typing import Optional, Callable, Tuple
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class FacePosition:
    """Face position in normalized coordinates (-1 to 1)."""
    x: float  # -1 (left) to 1 (right)
    y: float  # -1 (top) to 1 (bottom)
    size: float  # relative face size (0 to 1)
    confidence: float


class HeadTracker:
    """Track user's face and control robot head to follow."""

    def __init__(
        self,
        camera_index: int = 0,
        smoothing_factor: float = 0.3,
        dead_zone: float = 0.05,
        max_yaw: float = 30.0,
        max_pitch: float = 20.0,
        use_external_camera: bool = False,
    ):
        """Initialize head tracker.

        Args:
            camera_index: Camera device index (ignored if use_external_camera=True)
            smoothing_factor: Smoothing for head movement (0-1, higher = smoother)
            dead_zone: Dead zone to prevent jitter (0-1)
            max_yaw: Maximum yaw angle in degrees
            max_pitch: Maximum pitch angle in degrees
            use_external_camera: If True, use frames from set_frame() instead of opening camera
        """
        self.camera_index = camera_index
        self.smoothing_factor = smoothing_factor
        self.dead_zone = dead_zone
        self.max_yaw = max_yaw
        self.max_pitch = max_pitch
        self.use_external_camera = use_external_camera

        # Face detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        # State
        self.running = False
        self.cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Current tracked position
        self._current_yaw = 0.0
        self._current_pitch = 0.0
        self._target_yaw = 0.0
        self._target_pitch = 0.0
        self._last_face_time = 0.0
        self._face_lost_timeout = 2.0  # Return to center after 2s without face

        # Robot control callback
        self._robot_callback: Optional[Callable[[float, float], None]] = None

        # Frame callback for UI preview
        self._frame_callback: Optional[Callable[[np.ndarray], None]] = None

        # External frame (when use_external_camera=True)
        self._external_frame: Optional[np.ndarray] = None
        self._last_robot_update = 0.0

    def set_robot_callback(self, callback: Callable[[float, float], None]):
        """Set callback for robot head control.

        Args:
            callback: Function(yaw, pitch) to control robot head
        """
        self._robot_callback = callback

    def set_frame_callback(self, callback: Callable[[np.ndarray], None]):
        """Set callback for frame preview.

        Args:
            callback: Function(frame) to receive camera frames with face detection overlay
        """
        self._frame_callback = callback

    def set_frame(self, frame: np.ndarray):
        """Set external frame for tracking (when use_external_camera=True).

        Args:
            frame: BGR image from external source
        """
        with self._lock:
            self._external_frame = frame.copy() if frame is not None else None

    def process_external_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Process a single frame and return overlay (for external camera mode).

        This is a synchronous method for use when head tracking should be driven
        by an external camera source (e.g., Gradio webcam).

        Args:
            frame: BGR image

        Returns:
            Frame with overlay, or None if tracking not enabled
        """
        if not self.running:
            return None

        current_time = time.time()

        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)

        # Detect face
        face_pos = self._detect_face(frame)

        with self._lock:
            if face_pos:
                self._last_face_time = current_time

                # Apply dead zone
                if abs(face_pos.x) > self.dead_zone:
                    self._target_yaw = -face_pos.x * self.max_yaw
                if abs(face_pos.y) > self.dead_zone:
                    self._target_pitch = -face_pos.y * self.max_pitch
            else:
                # Face lost - return to center after timeout
                if current_time - self._last_face_time > self._face_lost_timeout:
                    self._target_yaw = 0.0
                    self._target_pitch = 0.0

            # Smooth movement
            self._current_yaw += (self._target_yaw - self._current_yaw) * self.smoothing_factor
            self._current_pitch += (self._target_pitch - self._current_pitch) * self.smoothing_factor

        # Update robot at fixed rate (50ms = 20Hz)
        update_interval = 0.05
        if current_time - self._last_robot_update >= update_interval:
            if self._robot_callback:
                self._robot_callback(self._current_yaw, self._current_pitch)
            self._last_robot_update = current_time

        # Return frame with overlay
        return self._draw_overlay(frame, face_pos)

    def start(self) -> bool:
        """Start head tracking.

        Returns:
            True if started successfully
        """
        if self.running:
            logger.warning("Head tracker already running")
            return True

        try:
            if self.use_external_camera:
                # External camera mode - don't open camera, just set running flag
                self.running = True
                logger.info("Head tracker started (external camera mode)")
                return True

            # Internal camera mode - open camera and start thread
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                logger.error(f"Failed to open camera {self.camera_index}")
                return False

            # Set camera properties for better performance
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)

            self.running = True
            self._thread = threading.Thread(target=self._tracking_loop, daemon=True)
            self._thread.start()

            logger.info("Head tracker started (internal camera mode)")
            return True

        except Exception as e:
            logger.error(f"Failed to start head tracker: {e}")
            return False

    def stop(self):
        """Stop head tracking."""
        self.running = False

        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

        if self.cap:
            self.cap.release()
            self.cap = None

        logger.info("Head tracker stopped")

    def _detect_face(self, frame: np.ndarray) -> Optional[FacePosition]:
        """Detect face in frame.

        Args:
            frame: BGR image

        Returns:
            FacePosition if face found, None otherwise
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )

        if len(faces) == 0:
            return None

        # Get largest face (assume it's the user)
        largest_face = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = largest_face

        # Calculate center of face
        center_x = x + w / 2
        center_y = y + h / 2

        # Normalize to -1 to 1
        frame_h, frame_w = frame.shape[:2]
        norm_x = (center_x / frame_w) * 2 - 1  # -1 (left) to 1 (right)
        norm_y = (center_y / frame_h) * 2 - 1  # -1 (top) to 1 (bottom)

        # Calculate relative size
        face_area = w * h
        frame_area = frame_w * frame_h
        rel_size = face_area / frame_area

        return FacePosition(
            x=norm_x,
            y=norm_y,
            size=rel_size,
            confidence=1.0,
        )

    def _draw_overlay(self, frame: np.ndarray, face_pos: Optional[FacePosition]) -> np.ndarray:
        """Draw tracking overlay on frame.

        Args:
            frame: Original frame
            face_pos: Detected face position

        Returns:
            Frame with overlay
        """
        overlay = frame.copy()
        h, w = frame.shape[:2]

        # Draw center crosshair
        cv2.line(overlay, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (0, 255, 0), 2)
        cv2.line(overlay, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (0, 255, 0), 2)

        # Draw dead zone
        dz_w = int(self.dead_zone * w)
        dz_h = int(self.dead_zone * h)
        cv2.rectangle(
            overlay,
            (w // 2 - dz_w, h // 2 - dz_h),
            (w // 2 + dz_w, h // 2 + dz_h),
            (0, 255, 0),
            1,
        )

        if face_pos:
            # Convert back to pixel coordinates
            face_x = int((face_pos.x + 1) / 2 * w)
            face_y = int((face_pos.y + 1) / 2 * h)

            # Draw face indicator
            radius = int(face_pos.size * w * 0.5)
            cv2.circle(overlay, (face_x, face_y), radius, (0, 0, 255), 2)
            cv2.circle(overlay, (face_x, face_y), 5, (0, 0, 255), -1)

            # Draw line from center to face
            cv2.line(overlay, (w // 2, h // 2), (face_x, face_y), (255, 0, 0), 2)

            # Show tracking info
            cv2.putText(
                overlay,
                f"Yaw: {self._current_yaw:.1f} Pitch: {self._current_pitch:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                overlay,
                "TRACKING",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        else:
            cv2.putText(
                overlay,
                "No face detected",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

        return overlay

    def _tracking_loop(self):
        """Main tracking loop."""
        last_update_time = time.time()
        update_interval = 0.05  # 20Hz robot update rate

        while self.running:
            try:
                ret, frame = self.cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)

                # Detect face
                face_pos = self._detect_face(frame)

                current_time = time.time()

                with self._lock:
                    if face_pos:
                        self._last_face_time = current_time

                        # Apply dead zone
                        if abs(face_pos.x) > self.dead_zone:
                            # Map face position to yaw angle (inverted for natural tracking)
                            self._target_yaw = -face_pos.x * self.max_yaw
                        if abs(face_pos.y) > self.dead_zone:
                            # Map face position to pitch angle
                            self._target_pitch = -face_pos.y * self.max_pitch

                    else:
                        # Face lost - return to center after timeout
                        if current_time - self._last_face_time > self._face_lost_timeout:
                            self._target_yaw = 0.0
                            self._target_pitch = 0.0

                    # Smooth movement
                    self._current_yaw += (self._target_yaw - self._current_yaw) * self.smoothing_factor
                    self._current_pitch += (self._target_pitch - self._current_pitch) * self.smoothing_factor

                # Update robot at fixed rate
                if current_time - last_update_time >= update_interval:
                    if self._robot_callback:
                        self._robot_callback(self._current_yaw, self._current_pitch)
                    last_update_time = current_time

                # Send frame to callback for preview
                if self._frame_callback:
                    overlay_frame = self._draw_overlay(frame, face_pos)
                    self._frame_callback(overlay_frame)

                # Small delay to prevent CPU overload
                time.sleep(0.01)

            except Exception as e:
                logger.error(f"Error in tracking loop: {e}")
                time.sleep(0.1)

    def get_current_angles(self) -> Tuple[float, float]:
        """Get current head angles.

        Returns:
            Tuple of (yaw, pitch) in degrees
        """
        with self._lock:
            return self._current_yaw, self._current_pitch

    @property
    def is_tracking(self) -> bool:
        """Check if actively tracking a face."""
        with self._lock:
            return time.time() - self._last_face_time < self._face_lost_timeout
