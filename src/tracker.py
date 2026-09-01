from deep_sort_realtime.deepsort_tracker import DeepSort


class PersonTracker:
    """
    DeepSORT wrapper for CrowdSense.

    Responsibilities:
    - maintain persistent person track IDs
    - survive short detection misses
    - allow tracker reset when recorded video restarts
    """

    def __init__(self):
        self._create_tracker()


    def _create_tracker(self):
        """
        Create a fresh DeepSORT tracker instance.
        """

        self.tracker = DeepSort(
            max_age=60,
            n_init=2,
            max_iou_distance=0.7,
            max_cosine_distance=0.3,
            nn_budget=100
        )


    def update(self, detections, frame):
        """
        Update DeepSORT using current-frame detections.

        detections format:
        [
            ([x, y, width, height], confidence, "person"),
            ...
        ]

        Returns:
            DeepSORT track objects
        """

        tracks = self.tracker.update_tracks(
            detections,
            frame=frame
        )

        return tracks


    def reset(self):
        """
        Reset all DeepSORT tracking state.

        Use this when a recorded video reaches the end
        and starts again from frame 0.
        """

        self._create_tracker()