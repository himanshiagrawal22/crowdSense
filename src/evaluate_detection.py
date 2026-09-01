import os
import cv2

from detector import PersonDetector


SEQUENCE_PATH = "../data/MOT17/ablation/MOT17-02-FRCNN"
IMAGE_PATH = os.path.join(SEQUENCE_PATH, "img1")
GT_PATH = os.path.join(SEQUENCE_PATH, "gt", "gt.txt")

IOU_THRESHOLD = 0.5
MAX_FRAMES = 299


def load_ground_truth(gt_path):
    ground_truth = {}

    with open(gt_path, "r") as file:
        for line in file:
            values = line.strip().split(",")

            frame_id = int(values[0])

            x = float(values[2])
            y = float(values[3])
            width = float(values[4])
            height = float(values[5])

            mark = int(float(values[6]))
            class_id = int(float(values[7]))

            # Valid pedestrian annotations only
            if mark != 1:
                continue

            if class_id != 1:
                continue

            x1 = x
            y1 = y
            x2 = x + width
            y2 = y + height

            if frame_id not in ground_truth:
                ground_truth[frame_id] = []

            ground_truth[frame_id].append(
                (x1, y1, x2, y2)
            )

    return ground_truth


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection_area = (
        intersection_width * intersection_height
    )

    box1_area = (
        (box1[2] - box1[0]) *
        (box1[3] - box1[1])
    )

    box2_area = (
        (box2[2] - box2[0]) *
        (box2[3] - box2[1])
    )

    union_area = (
        box1_area +
        box2_area -
        intersection_area
    )

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


def match_detections(gt_boxes, predicted_boxes):
    matched_gt = set()
    matched_predictions = set()

    candidates = []

    # Calculate all valid IoU matches
    for pred_index, prediction in enumerate(predicted_boxes):
        for gt_index, gt_box in enumerate(gt_boxes):
            iou = calculate_iou(
                prediction,
                gt_box
            )

            if iou >= IOU_THRESHOLD:
                candidates.append(
                    (
                        iou,
                        pred_index,
                        gt_index
                    )
                )

    # Highest IoU match first
    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    for iou, pred_index, gt_index in candidates:

        if pred_index in matched_predictions:
            continue

        if gt_index in matched_gt:
            continue

        matched_predictions.add(
            pred_index
        )

        matched_gt.add(
            gt_index
        )

    true_positives = len(
        matched_predictions
    )

    false_positives = (
        len(predicted_boxes) -
        true_positives
    )

    false_negatives = (
        len(gt_boxes) -
        true_positives
    )

    return (
        true_positives,
        false_positives,
        false_negatives
    )


def main():
    detector = PersonDetector(
        model_path="rtdetr-l.pt",
        confidence=0.4,
        image_size=480
    )

    ground_truth = load_ground_truth(
        GT_PATH
    )

    total_tp = 0
    total_fp = 0
    total_fn = 0

    processed_frames = 0

    print(
        "\n=========================================="
    )
    print(
        "     RT-DETR DETECTION EVALUATION"
    )
    print(
        "=========================================="
    )

    for frame_id in range(
        1,
        MAX_FRAMES + 1
    ):
        image_name = (
            f"{frame_id:06d}.jpg"
        )

        image_file = os.path.join(
            IMAGE_PATH,
            image_name
        )

        frame = cv2.imread(
            image_file
        )

        if frame is None:
            continue

        detections = detector.detect(
            frame
        )

        gt_boxes = ground_truth.get(
            frame_id,
            []
        )

        predicted_boxes = [
            detection["bbox"]
            for detection in detections
        ]

        tp, fp, fn = match_detections(
            gt_boxes,
            predicted_boxes
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        processed_frames += 1

        if frame_id % 25 == 0:
            print(
                f"Processed Frame "
                f"{frame_id}/{MAX_FRAMES}"
            )

    precision_denominator = (
        total_tp + total_fp
    )

    if precision_denominator > 0:
        precision = (
            total_tp /
            precision_denominator
        )
    else:
        precision = 0.0

    recall_denominator = (
        total_tp + total_fn
    )

    if recall_denominator > 0:
        recall = (
            total_tp /
            recall_denominator
        )
    else:
        recall = 0.0

    if precision + recall > 0:
        f1_score = (
            2 *
            precision *
            recall /
            (precision + recall)
        )
    else:
        f1_score = 0.0

    print()
    print(
        "=========================================="
    )
    print(
        "             RESULTS"
    )
    print(
        "=========================================="
    )

    print(
        f"Processed Frames: "
        f"{processed_frames}"
    )

    print(
        f"IoU Threshold: "
        f"{IOU_THRESHOLD}"
    )

    print(
        f"Confidence Threshold: "
        f"{detector.confidence}"
    )

    print(
        f"True Positives (TP): "
        f"{total_tp}"
    )

    print(
        f"False Positives (FP): "
        f"{total_fp}"
    )

    print(
        f"False Negatives (FN): "
        f"{total_fn}"
    )

    print(
        f"Precision: "
        f"{precision:.4f}"
    )

    print(
        f"Recall: "
        f"{recall:.4f}"
    )

    print(
        f"F1 Score: "
        f"{f1_score:.4f}"
    )

    print(
        "=========================================="
    )


if __name__ == "__main__":
    main()