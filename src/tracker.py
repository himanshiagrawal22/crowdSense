import time
import torch

from deep_sort_realtime.deepsort_tracker import DeepSort

if __package__:
    from .openvino_embedder import OpenVINOEmbedder
else:
    from openvino_embedder import OpenVINOEmbedder


# Limit CPU thread overhead
torch.set_num_threads(4)


class PersonTracker:
    """
    OpenVINO-optimized DeepSORT tracker for CrowdSense
    with detailed internal performance profiling.
    """

    def __init__(self):

        # Initialize OpenVINO MobileNetV2 embedder
        self.embedder = OpenVINOEmbedder()

        print("[Tracker] OpenVINO MobileNetV2 initialized")

        self.frame_count = 0

        self.timings = {}

        self._create_tracker()

    def _create_tracker(self):

        self.tracker = DeepSort(
            max_age=30,
            n_init=3,
            max_iou_distance=0.7,
            max_cosine_distance=0.3,
            nn_budget=20,
            embedder=None
        )

        # Use OpenVINO instead of PyTorch MobileNet
        self.tracker.embedder = self.embedder

        # Install internal performance profiling
        self._install_profiling()

    def _timed_method(self, original_method, name):

        def wrapper(*args, **kwargs):

            start = time.perf_counter()

            try:

                return original_method(*args, **kwargs)

            finally:

                elapsed = (
                    time.perf_counter() - start
                ) * 1000.0

                self.timings[name] = (
                    self.timings.get(name, 0.0)
                    + elapsed
                )

        return wrapper

    def _install_profiling(self):

        # Bounding box cropping
        self.tracker.crop_bb = self._timed_method(
            self.tracker.crop_bb,
            "cropping"
        )

        # Complete appearance embedding generation
        self.tracker.generate_embeds = self._timed_method(
            self.tracker.generate_embeds,
            "embedding_total"
        )

        # OpenVINO prediction, including preprocessing
        self.tracker.embedder = self._create_profiled_embedder()

        # Internal DeepSORT tracker
        internal_tracker = self.tracker.tracker

        # Kalman filter prediction
        internal_tracker.predict = self._timed_method(
            internal_tracker.predict,
            "kalman_prediction"
        )

        # Complete tracker update
        internal_tracker.update = self._timed_method(
            internal_tracker.update,
            "tracker_update"
        )

        # Appearance matching and data association
        internal_tracker._match = self._timed_method(
            internal_tracker._match,
            "matching"
        )

    def _create_profiled_embedder(self):

        parent = self

        class ProfiledEmbedder:

            def predict(self, images):

                start = time.perf_counter()

                try:

                    return parent.embedder.predict(images)

                finally:

                    elapsed = (
                        time.perf_counter() - start
                    ) * 1000.0

                    parent.timings["openvino_prediction"] = (
                        parent.timings.get(
                            "openvino_prediction", 0.0
                        )
                        + elapsed
                    )

        return ProfiledEmbedder()

    def update(self, detections, frame):

        self.frame_count += 1

        self.timings = {}

        total_start = time.perf_counter()

        # Run complete DeepSORT tracking
        tracks = self.tracker.update_tracks(
            detections,
            frame=frame
        )

        filter_start = time.perf_counter()

        current_tracks = []

        for track in tracks:

            if not track.is_confirmed():
                continue

            if track.time_since_update > 0:
                continue

            current_tracks.append(track)

        filtering_time = (
            time.perf_counter() - filter_start
        ) * 1000.0

        total_time = (
            time.perf_counter() - total_start
        ) * 1000.0

        cropping_time = self.timings.get(
            "cropping", 0.0
        )

        embedding_total = self.timings.get(
            "embedding_total", 0.0
        )

        openvino_time = self.timings.get(
            "openvino_prediction", 0.0
        )

        kalman_time = self.timings.get(
            "kalman_prediction", 0.0
        )

        matching_time = self.timings.get(
            "matching", 0.0
        )

        tracker_update_time = self.timings.get(
            "tracker_update", 0.0
        )

        # Exclude matching because it is already
        # included in the complete tracker update.
        track_management_time = max(
            0.0,
            tracker_update_time - matching_time
        )

        embedding_overhead = max(
            0.0,
            embedding_total
            - cropping_time
            - openvino_time
        )

        accounted_time = (
            embedding_total
            + kalman_time
            + tracker_update_time
            + filtering_time
        )

        other_time = max(
            0.0,
            total_time - accounted_time
        )

        # Print profiling every processed frame
        if True:

            print("\n" + "=" * 55)

            print("[DeepSORT Internal Performance]")

            print(
                f"Frame Number       : {self.frame_count}"
            )

            print(
                f"Input Detections   : {len(detections)}"
            )

            print(
                f"Confirmed Tracks   : {len(current_tracks)}"
            )

            print("-" * 55)

            print(
                f"Bounding Box Crop  : {cropping_time:.2f} ms"
            )

            print(
                f"OpenVINO Predict   : {openvino_time:.2f} ms"
            )

            print(
                f"Embedding Overhead : {embedding_overhead:.2f} ms"
            )

            print(
                f"Kalman Prediction  : {kalman_time:.2f} ms"
            )

            print(
                f"Data Association   : {matching_time:.2f} ms"
            )

            print(
                f"Track Management   : {track_management_time:.2f} ms"
            )

            print(
                f"Track Filtering    : {filtering_time:.2f} ms"
            )

            print(
                f"Other Overhead     : {other_time:.2f} ms"
            )

            print("-" * 55)

            print(
                f"Total DeepSORT     : {total_time:.2f} ms"
            )

            print("=" * 55 + "\n")

        return current_tracks

    def reset(self):

        self.frame_count = 0

        self.timings = {}

        self._create_tracker()