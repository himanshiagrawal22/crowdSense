from collections import defaultdict, deque
import math


class TrajectoryManager:

    def __init__(self, max_history=15):
        self.history = defaultdict(
            lambda: deque(maxlen=max_history)
        )

    def update(self, track_id, bbox):

        left, top, right, bottom = bbox

        center_x = int((left + right) / 2)
        center_y = int((top + bottom) / 2)

        new_center = (center_x, center_y)

        points = self.history[track_id]

        # Ignore unrealistic sudden jumps
        if len(points) > 0:

            old_x, old_y = points[-1]

            distance = math.sqrt(
                (center_x - old_x) ** 2 +
                (center_y - old_y) ** 2
            )

            if distance > 100:
                return points[-1]

        points.append(new_center)

        return new_center

    def get_trajectory(self, track_id):
        return list(self.history[track_id])

    def get_direction(self, track_id, min_movement=12):

        points = self.history[track_id]

        # Need enough points
        if len(points) < 8:
            return "Calculating"

        # Compare averaged old and recent positions
        old_points = list(points)[-8:-4]
        new_points = list(points)[-4:]

        old_x = sum(p[0] for p in old_points) / len(old_points)
        old_y = sum(p[1] for p in old_points) / len(old_points)

        new_x = sum(p[0] for p in new_points) / len(new_points)
        new_y = sum(p[1] for p in new_points) / len(new_points)

        dx = new_x - old_x
        dy = new_y - old_y

        if abs(dx) < min_movement and abs(dy) < min_movement:
            return "Stationary"

        if abs(dx) > abs(dy):

            if dx > 0:
                return "Right"

            return "Left"

        else:

            if dy > 0:
                return "Down"

            return "Up"