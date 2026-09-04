from deep_sort_realtime.deepsort_tracker import DeepSort


class PersonTracker:
    """
    DeepSORT wrapper for CrowdSense.

    Responsibilities:
    - maintain persistent person track IDs
    - survive short detection misses internally
    - return only tracks associated with the current frame
    - prevent stale predicted tracks from being counted as people
    - allow tracker reset when a recorded video restarts
    """

    def __init__(self):
        self._create_tracker()


    def _create_tracker(self):
        """
        Create a fresh DeepSORT tracker instance.
        """

        self.tracker = DeepSort(

            # Keep lost tracks internally for a short period
            # so the same ID can be recovered after a brief miss.
            max_age=30,

            # Require multiple detections before confirming.
            n_init=3,

            max_iou_distance=0.7,

            max_cosine_distance=0.3,

            nn_budget=100
        )


    def update(
        self,
        detections,
        frame
    ):
        """
        Update DeepSORT using detections from the current frame.

        detections format:

        [
            ([x, y, width, height], confidence, "person"),
            ...
        ]

        IMPORTANT:
        DeepSORT may internally retain old confirmed tracks when
        a detection disappears temporarily.

        CrowdSense must NOT count such predicted/stale tracks as
        current people.

        Therefore only tracks updated in the current frame
        (time_since_update == 0) are returned.
        """

        tracks = self.tracker.update_tracks(
            detections,
            frame=frame
        )


        current_tracks = []


        for track in tracks:

            # Ignore tentative tracks.
            if not track.is_confirmed():
                continue


            # Critical live-counting safeguard:
            # ignore tracks that were not matched with a
            # detection in the CURRENT frame.
            if track.time_since_update > 0:
                continue


            current_tracks.append(
                track
            )


        return current_tracks


    def reset(self):
        """
        Reset all DeepSORT tracking state.

        Used when a recorded video restarts.
        """

        self._create_tracker()