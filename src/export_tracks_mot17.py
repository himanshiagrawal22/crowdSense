import os
import cv2

from detector import PersonDetector
from tracker import PersonTracker


SEQUENCE_PATH = "../data/MOT17/ablation/MOT17-02-FRCNN"
IMAGE_PATH = os.path.join(SEQUENCE_PATH, "img1")

OUTPUT_DIR = "../outputs/tracking"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "MOT17-02-FRCNN.txt"
)

IMAGE_SIZE = 480
CONFIDENCE = 0.4


def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    detector = PersonDetector(
        model_path="rtdetr-l.pt",
        confidence=CONFIDENCE,
        image_size=IMAGE_SIZE
    )

    tracker = PersonTracker()

    image_files = sorted([
        file_name
        for file_name in os.listdir(IMAGE_PATH)
        if file_name.lower().endswith(".jpg")
    ])

    print(
        "\n=========================================="
    )
    print(
        "      DEEPSORT TRACK EXPORT"
    )
    print(
        "=========================================="
    )

    print(
        f"Frames Found: {len(image_files)}"
    )

    print(
        f"Detection Resolution: {IMAGE_SIZE}"
    )

    print(
        f"Detection Confidence: {CONFIDENCE}"
    )

    total_tracks_written = 0

    with open(
        OUTPUT_FILE,
        "w"
    ) as output_file:

        for index, image_name in enumerate(
            image_files,
            start=1
        ):

            image_path = os.path.join(
                IMAGE_PATH,
                image_name
            )

            frame = cv2.imread(
                image_path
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

            frame_id = int(
                os.path.splitext(
                    image_name
                )[0]
            )

            for track in tracks:

                if not track.is_confirmed():
                    continue

                track_id = track.track_id

                left, top, right, bottom = (
                    track.to_ltrb()
                )

                width = right - left
                height = bottom - top

                # MOTChallenge result format:
                #
                # frame,
                # id,
                # bb_left,
                # bb_top,
                # bb_width,
                # bb_height,
                # confidence,
                # x,
                # y,
                # z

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

            if index % 25 == 0:
                print(
                    f"Processed "
                    f"{index}/{len(image_files)} "
                    f"frames"
                )

    print()
    print(
        "=========================================="
    )

    print(
        "TRACK EXPORT COMPLETE"
    )

    print(
        f"Tracking Rows Written: "
        f"{total_tracks_written}"
    )

    print(
        f"Output File:"
    )

    print(
        OUTPUT_FILE
    )

    print(
        "=========================================="
    )


if __name__ == "__main__":
    main()