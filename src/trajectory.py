
from collections import defaultdict, deque
import math


class TrajectoryManager:
    """
    Tracks person movement, direction and speed.

    Improvements:
    - Rejects unrealistic position jumps
    - Calculates speed using timestamps
    - Smooths speed measurements
    - Maintains backward compatibility
    - Supports zone-wise average speed
    """

    def __init__(
        self,
        max_history=15,
        max_jump=100,
        speed_window=5,
        smoothing_factor=0.3,
        min_speed=2.0
    ):
        if max_history < 2:
            raise ValueError("max_history must be at least 2")

        if speed_window < 1:
            raise ValueError("speed_window must be at least 1")

        if not 0 < smoothing_factor <= 1:
            raise ValueError(
                "smoothing_factor must be between 0 and 1"
            )

        self.history = defaultdict(
            lambda: deque(maxlen=max_history)
        )

        self.timed_history = defaultdict(
            lambda: deque(maxlen=max_history)
        )

        self.smoothed_speeds = {}

        self.max_jump = max_jump
        self.speed_window = speed_window
        self.smoothing_factor = smoothing_factor
        self.min_speed = min_speed

    def update(self, track_id, bbox, timestamp=None):
        """
        Update a person's position.

        timestamp must be in seconds.
        """

        left, top, right, bottom = bbox

        center_x = int((left + right) / 2)
        center_y = int((top + bottom) / 2)

        new_center = (center_x, center_y)

        points = self.history[track_id]

        if points:
            old_x, old_y = points[-1]

            distance = math.hypot(
                center_x - old_x,
                center_y - old_y
            )

            if distance > self.max_jump:
                return points[-1]

        if timestamp is not None:
            timestamp = float(timestamp)

            if not math.isfinite(timestamp):
                raise ValueError(
                    "Timestamp must be finite."
                )

            timed_points = self.timed_history[track_id]

            if (
                timed_points
                and timestamp <= timed_points[-1][0]
            ):
                return points[-1] if points else new_center

            timed_points.append(
                (timestamp, center_x, center_y)
            )

        points.append(new_center)

        return new_center

    def get_trajectory(self, track_id):
        return list(self.history.get(track_id, []))

    def get_direction(self, track_id, min_movement=12):
        """
        Estimate direction from recent positions.
        """

        points = list(self.history.get(track_id, []))

        if len(points) < 8:
            return "Calculating"

        old_points = points[-8:-4]
        new_points = points[-4:]

        old_x = sum(p[0] for p in old_points) / 4
        old_y = sum(p[1] for p in old_points) / 4

        new_x = sum(p[0] for p in new_points) / 4
        new_y = sum(p[1] for p in new_points) / 4

        dx = new_x - old_x
        dy = new_y - old_y

        if (
            abs(dx) < min_movement
            and abs(dy) < min_movement
        ):
            return "Stationary"

        if abs(dx) > abs(dy):
            return "Right" if dx > 0 else "Left"

        return "Down" if dy > 0 else "Up"

    def get_speed(self, track_id):
        """
        Return smoothed movement speed in pixels/sec.

        Returns None when timestamps are unavailable.
        """

        points = list(
            self.timed_history.get(track_id, [])
        )

        if len(points) < 2:
            return None

        recent = points[-(self.speed_window + 1):]

        total_distance = 0.0
        total_time = 0.0

        for index in range(1, len(recent)):
            t1, x1, y1 = recent[index - 1]
            t2, x2, y2 = recent[index]

            dt = t2 - t1

            if dt <= 0:
                continue

            distance = math.hypot(
                x2 - x1,
                y2 - y1
            )

            total_distance += distance
            total_time += dt

        if total_time <= 0:
            return None

        raw_speed = total_distance / total_time

        if raw_speed < self.min_speed:
            raw_speed = 0.0

        previous_speed = self.smoothed_speeds.get(
            track_id
        )

        if previous_speed is None:
            smoothed_speed = raw_speed
        else:
            alpha = self.smoothing_factor

            smoothed_speed = (
                alpha * raw_speed
                + (1 - alpha) * previous_speed
            )

        self.smoothed_speeds[track_id] = smoothed_speed

        return smoothed_speed

    def get_zone_average_speeds(self, track_zones):
        """
        Calculate average speed for each zone.

        track_zones:
        {
            1: "Zone A",
            2: "Zone A",
            3: "Zone B"
        }
        """

        zone_speeds = defaultdict(list)

        for track_id, zone_name in track_zones.items():

            if zone_name is None:
                continue

            speed = self.get_speed(track_id)

            if speed is not None:
                zone_speeds[zone_name].append(speed)

        return {
            zone: sum(speeds) / len(speeds)
            for zone, speeds in zone_speeds.items()
            if speeds
        }

    def remove_track(self, track_id):
        """
        Remove history for an inactive track.
        """

        self.history.pop(track_id, None)
        self.timed_history.pop(track_id, None)
        self.smoothed_speeds.pop(track_id, None)

    def reset(self):
        """
        Reset all tracking histories.
        """

        self.history.clear()
        self.timed_history.clear()
        self.smoothed_speeds.clear()

