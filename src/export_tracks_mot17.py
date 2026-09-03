import os
import time
import cv2

from detector import PersonDetector
from tracker import PersonTracker


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATASET_ROOT = os.path.join(
    PROJECT_ROOT,
    "data",
    "MOT17",
    "ablation"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "tracking"
)

SEQUENCES = [
    "MOT17-02-FRCNN",
    "MOT17-04-FRCNN",
    "MOT17-05-FRCNN",
    "MOT17-09-FRCNN",
    "MOT17-10-FRCNN",
    "MOT17-11-FRCNN",
    "MOT17-13-FRCNN",
]

MODEL_PATH = "rtdetr-l.pt"

IMAGE_SIZE = 480
CONFIDENCE = 0.4


def export_sequence(
    detector,
    sequence_name
):

    sequence_path = os.path.join(
        DATASET_ROOT,
        sequence_name
    )

    image_path = os.path.join(
        sequence_path,
        "img1"
    )

    output_file_path = os.path.join(
        OUTPUT_DIR,
        f"{sequence_name}.txt"
    )

    if not os.path.isdir(image_path):
        raise FileNotFoundError(
            f"Image directory not found: "
            f"{image_path}"
        )

    image_files = sorted(
        [
            file_name
            for file_name in os.listdir(
                image_path
            )
            if file_name.lower().endswith(
                (
                    ".jpg",
                    ".jpeg",
                    ".png"
                )
            )
        ]
    )

    tracker = PersonTracker()

    total_tracks_written = 0

    start_time = time.time()

    print()
    print(
        "=" * 65
    )
    print(
        f"TRACKING SEQUENCE: {sequence_name}"
    )
    print(
        "=" * 65
    )
    print(
        f"Frames Found        : "
        f"{len(image_files)}"
    )
    print(
        f"Detection Resolution: "
        f"{IMAGE_SIZE}"
    )
    print(
        f"Detection Confidence: "
        f"{CONFIDENCE}"
    )

    with open(
        output_file_path,
        "w",
        encoding="utf-8"
    ) as output_file:

        for index, image_name in enumerate(
            image_files,
            start=1
        ):

            current_image_path = os.path.join(
                image_path,
                image_name
            )

            frame = cv2.imread(
                current_image_path
            )

            if frame is None:
                print(
                    f"Could not read: "
                    f"{image_name}"
                )
                continue

            detections = (
                detector.detect_for_tracking(
                    frame
                )
            )

            tracks = tracker.update(
                detections,
                frame
            )

            try:
                frame_id = int(
                    os.path.splitext(
                        image_name
                    )[0]
                )
            except ValueError:
                continue

            for track in tracks:

                if not track.is_confirmed():
                    continue

                if track.time_since_update > 0:
                    continue

                track_id = track.track_id

                left, top, right, bottom = (
                    track.to_ltrb()
                )

                width = right - left
                height = bottom - top

                if width <= 0 or height <= 0:
                    continue

                line = (
                    f"{frame_id},"
                    f"{track_id},"
                    f"{left:.2f},"
                    f"{top:.2f},"
                    f"{width:.2f},"
                    f"{height:.2f},"
                    f"1,-1,-1,-1\n"
                )

                output_file.write(
                    line
                )

                total_tracks_written += 1

            if (
                index % 25 == 0
                or
                index == len(image_files)
            ):
                print(
                    f"{sequence_name}: "
                    f"{index}/{len(image_files)} "
                    f"frames"
                )

    elapsed_time = (
        time.time()
        -
        start_time
    )

    if elapsed_time > 0:
        fps = (
            len(image_files)
            /
            elapsed_time
        )
    else:
        fps = 0.0

    print()
    print(
        f"Sequence complete    : "
        f"{sequence_name}"
    )
    print(
        f"Rows written         : "
        f"{total_tracks_written}"
    )
    print(
        f"Elapsed time         : "
        f"{elapsed_time:.2f} s"
    )
    print(
        f"Processing FPS       : "
        f"{fps:.2f}"
    )
    print(
        f"Output               : "
        f"{output_file_path}"
    )

    return {
        "sequence": sequence_name,
        "frames": len(image_files),
        "rows": total_tracks_written,
        "elapsed_seconds": elapsed_time,
        "fps": fps,
        "output_file": output_file_path,
    }


def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    print()
    print(
        "=" * 65
    )
    print(
        "CROWDSENSE - RT-DETR + DEEPSORT"
    )
    print(
        "MULTI-SEQUENCE MOT17 TRACK EXPORT"
    )
    print(
        "=" * 65
    )
    print(
        f"Dataset root : "
        f"{DATASET_ROOT}"
    )
    print(
        f"Sequences    : "
        f"{len(SEQUENCES)}"
    )
    print(
        f"Model        : "
        f"{MODEL_PATH}"
    )
    print(
        f"Image size   : "
        f"{IMAGE_SIZE}"
    )
    print(
        f"Confidence   : "
        f"{CONFIDENCE}"
    )

    detector = PersonDetector(
        model_path=MODEL_PATH,
        confidence=CONFIDENCE,
        image_size=IMAGE_SIZE
    )

    results = []

    total_start_time = time.time()

    for sequence_name in SEQUENCES:

        result = export_sequence(
            detector,
            sequence_name
        )

        results.append(
            result
        )

    total_elapsed_time = (
        time.time()
        -
        total_start_time
    )

    total_frames = sum(
        result["frames"]
        for result in results
    )

    total_rows = sum(
        result["rows"]
        for result in results
    )

    if total_elapsed_time > 0:
        overall_fps = (
            total_frames
            /
            total_elapsed_time
        )
    else:
        overall_fps = 0.0

    print()
    print()
    print(
        "=" * 80
    )
    print(
        "TRACK EXPORT SUMMARY"
    )
    print(
        "=" * 80
    )

    print(
        f"{'Sequence':<20}"
        f"{'Frames':>10}"
        f"{'Rows':>12}"
        f"{'FPS':>10}"
    )

    print(
        "-" * 80
    )

    for result in results:

        print(
            f"{result['sequence']:<20}"
            f"{result['frames']:>10}"
            f"{result['rows']:>12}"
            f"{result['fps']:>10.2f}"
        )

    print(
        "-" * 80
    )

    print(
        f"{'OVERALL':<20}"
        f"{total_frames:>10}"
        f"{total_rows:>12}"
        f"{overall_fps:>10.2f}"
    )

    print(
        "=" * 80
    )

    print(
        f"Tracking outputs saved in:"
    )
    print(
        OUTPUT_DIR
    )

    print(
        "=" * 80
    )


if __name__ == "__main__":
    main()