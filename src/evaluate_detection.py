import os
import csv
import time
import cv2

from detector import PersonDetector


# ============================================================
# CROWD SENSE - MULTI-SEQUENCE RT-DETR DETECTION EVALUATION
# ============================================================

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
    "evaluation"
)

RESULTS_CSV = os.path.join(
    OUTPUT_DIR,
    "detection_results.csv"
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

CONFIDENCE_THRESHOLD = 0.4
IMAGE_SIZE = 480
IOU_THRESHOLD = 0.5


# ============================================================
# GROUND TRUTH
# ============================================================

def load_ground_truth(gt_path):
    """
    Load valid MOT17 pedestrian annotations.

    MOT17 gt.txt format:
    frame, id, x, y, width, height,
    mark, class, visibility
    """

    ground_truth = {}

    with open(gt_path, "r") as file:

        for line in file:
            values = line.strip().split(",")

            if len(values) < 8:
                continue

            frame_id = int(values[0])

            x = float(values[2])
            y = float(values[3])
            width = float(values[4])
            height = float(values[5])

            mark = int(float(values[6]))
            class_id = int(float(values[7]))

            # Only valid pedestrian annotations
            if mark != 1:
                continue

            # MOT pedestrian class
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


# ============================================================
# IOU
# ============================================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(
        0,
        x2 - x1
    )

    intersection_height = max(
        0,
        y2 - y1
    )

    intersection_area = (
        intersection_width
        *
        intersection_height
    )

    box1_width = max(
        0,
        box1[2] - box1[0]
    )

    box1_height = max(
        0,
        box1[3] - box1[1]
    )

    box2_width = max(
        0,
        box2[2] - box2[0]
    )

    box2_height = max(
        0,
        box2[3] - box2[1]
    )

    box1_area = (
        box1_width
        *
        box1_height
    )

    box2_area = (
        box2_width
        *
        box2_height
    )

    union_area = (
        box1_area
        +
        box2_area
        -
        intersection_area
    )

    if union_area <= 0:
        return 0.0

    return (
        intersection_area
        /
        union_area
    )


# ============================================================
# DETECTION MATCHING
# ============================================================

def match_detections(
    gt_boxes,
    predicted_boxes
):
    """
    Greedy one-to-one matching using highest IoU first.
    """

    matched_gt = set()
    matched_predictions = set()

    candidates = []

    for pred_index, prediction in enumerate(
        predicted_boxes
    ):
        for gt_index, gt_box in enumerate(
            gt_boxes
        ):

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

    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    for (
        _,
        pred_index,
        gt_index
    ) in candidates:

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
        len(predicted_boxes)
        -
        true_positives
    )

    false_negatives = (
        len(gt_boxes)
        -
        true_positives
    )

    return (
        true_positives,
        false_positives,
        false_negatives
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    true_positives,
    false_positives,
    false_negatives
):

    precision_denominator = (
        true_positives
        +
        false_positives
    )

    if precision_denominator > 0:
        precision = (
            true_positives
            /
            precision_denominator
        )
    else:
        precision = 0.0

    recall_denominator = (
        true_positives
        +
        false_negatives
    )

    if recall_denominator > 0:
        recall = (
            true_positives
            /
            recall_denominator
        )
    else:
        recall = 0.0

    if precision + recall > 0:
        f1_score = (
            2
            *
            precision
            *
            recall
            /
            (
                precision
                +
                recall
            )
        )
    else:
        f1_score = 0.0

    return (
        precision,
        recall,
        f1_score
    )


# ============================================================
# SEQUENCE EVALUATION
# ============================================================

def evaluate_sequence(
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

    gt_path = os.path.join(
        sequence_path,
        "gt",
        "gt.txt"
    )

    if not os.path.isdir(image_path):
        raise FileNotFoundError(
            f"Image directory not found: "
            f"{image_path}"
        )

    if not os.path.isfile(gt_path):
        raise FileNotFoundError(
            f"Ground truth not found: "
            f"{gt_path}"
        )

    ground_truth = load_ground_truth(
        gt_path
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

    total_frames = len(
        image_files
    )

    total_tp = 0
    total_fp = 0
    total_fn = 0

    processed_frames = 0

    sequence_start_time = time.time()

    print()
    print(
        "=" * 60
    )

    print(
        f"Evaluating: {sequence_name}"
    )

    print(
        f"Frames available: {total_frames}"
    )

    print(
        "=" * 60
    )

    for index, image_name in enumerate(
        image_files,
        start=1
    ):

        try:
            frame_id = int(
                os.path.splitext(
                    image_name
                )[0]
            )
        except ValueError:
            continue

        image_file = os.path.join(
            image_path,
            image_name
        )

        frame = cv2.imread(
            image_file
        )

        if frame is None:
            print(
                f"Warning: Could not read "
                f"{image_file}"
            )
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

        if (
            index % 25 == 0
            or
            index == total_frames
        ):
            print(
                f"{sequence_name}: "
                f"{index}/{total_frames} frames"
            )

    elapsed_time = (
        time.time()
        -
        sequence_start_time
    )

    precision, recall, f1_score = (
        calculate_metrics(
            total_tp,
            total_fp,
            total_fn
        )
    )

    if elapsed_time > 0:
        evaluation_fps = (
            processed_frames
            /
            elapsed_time
        )
    else:
        evaluation_fps = 0.0

    result = {
        "sequence": sequence_name,
        "frames": processed_frames,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1_score,
        "elapsed_seconds": elapsed_time,
        "evaluation_fps": evaluation_fps,
    }

    print()
    print(
        f"Results - {sequence_name}"
    )

    print(
        f"TP        : {total_tp}"
    )

    print(
        f"FP        : {total_fp}"
    )

    print(
        f"FN        : {total_fn}"
    )

    print(
        f"Precision : {precision:.4f}"
    )

    print(
        f"Recall    : {recall:.4f}"
    )

    print(
        f"F1 Score  : {f1_score:.4f}"
    )

    print(
        f"Eval FPS  : {evaluation_fps:.2f}"
    )

    return result


# ============================================================
# CSV OUTPUT
# ============================================================

def save_results_csv(
    results,
    overall_result
):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    fieldnames = [
        "sequence",
        "frames",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "elapsed_seconds",
        "evaluation_fps",
    ]

    with open(
        RESULTS_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in results:

            row = result.copy()

            row["precision"] = (
                f"{row['precision']:.6f}"
            )

            row["recall"] = (
                f"{row['recall']:.6f}"
            )

            row["f1"] = (
                f"{row['f1']:.6f}"
            )

            row["elapsed_seconds"] = (
                f"{row['elapsed_seconds']:.2f}"
            )

            row["evaluation_fps"] = (
                f"{row['evaluation_fps']:.4f}"
            )

            writer.writerow(
                row
            )

        overall_row = (
            overall_result.copy()
        )

        overall_row["precision"] = (
            f"{overall_row['precision']:.6f}"
        )

        overall_row["recall"] = (
            f"{overall_row['recall']:.6f}"
        )

        overall_row["f1"] = (
            f"{overall_row['f1']:.6f}"
        )

        overall_row["elapsed_seconds"] = (
            f"{overall_row['elapsed_seconds']:.2f}"
        )

        overall_row["evaluation_fps"] = (
            f"{overall_row['evaluation_fps']:.4f}"
        )

        writer.writerow(
            overall_row
        )


# ============================================================
# FINAL TABLE
# ============================================================

def print_final_summary(
    results,
    overall_result
):

    print()
    print()
    print(
        "=" * 100
    )

    print(
        "CROWDSENSE - RT-DETR MULTI-SEQUENCE "
        "DETECTION EVALUATION"
    )

    print(
        "=" * 100
    )

    header = (
        f"{'Sequence':<20}"
        f"{'Frames':>8}"
        f"{'TP':>9}"
        f"{'FP':>9}"
        f"{'FN':>9}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
    )

    print(
        header
    )

    print(
        "-" * 100
    )

    for result in results:

        print(
            f"{result['sequence']:<20}"
            f"{result['frames']:>8}"
            f"{result['tp']:>9}"
            f"{result['fp']:>9}"
            f"{result['fn']:>9}"
            f"{result['precision']:>12.4f}"
            f"{result['recall']:>12.4f}"
            f"{result['f1']:>12.4f}"
        )

    print(
        "-" * 100
    )

    print(
        f"{'OVERALL':<20}"
        f"{overall_result['frames']:>8}"
        f"{overall_result['tp']:>9}"
        f"{overall_result['fp']:>9}"
        f"{overall_result['fn']:>9}"
        f"{overall_result['precision']:>12.4f}"
        f"{overall_result['recall']:>12.4f}"
        f"{overall_result['f1']:>12.4f}"
    )

    print(
        "=" * 100
    )

    print(
        f"IoU threshold        : "
        f"{IOU_THRESHOLD}"
    )

    print(
        f"Confidence threshold : "
        f"{CONFIDENCE_THRESHOLD}"
    )

    print(
        f"RT-DETR image size   : "
        f"{IMAGE_SIZE}"
    )

    print(
        f"Results CSV          : "
        f"{RESULTS_CSV}"
    )

    print(
        "=" * 100
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print(
        "=" * 60
    )

    print(
        "CROWDSENSE"
    )

    print(
        "RT-DETR MULTI-SEQUENCE "
        "DETECTION EVALUATION"
    )

    print(
        "=" * 60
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
        f"Confidence   : "
        f"{CONFIDENCE_THRESHOLD}"
    )

    print(
        f"Image size   : "
        f"{IMAGE_SIZE}"
    )

    print(
        f"IoU threshold: "
        f"{IOU_THRESHOLD}"
    )

    detector = PersonDetector(
        model_path=MODEL_PATH,
        confidence=CONFIDENCE_THRESHOLD,
        image_size=IMAGE_SIZE
    )

    results = []

    overall_tp = 0
    overall_fp = 0
    overall_fn = 0
    overall_frames = 0

    total_start_time = time.time()

    for sequence_name in SEQUENCES:

        result = evaluate_sequence(
            detector,
            sequence_name
        )

        results.append(
            result
        )

        overall_tp += result["tp"]
        overall_fp += result["fp"]
        overall_fn += result["fn"]
        overall_frames += result["frames"]

    total_elapsed_time = (
        time.time()
        -
        total_start_time
    )

    (
        overall_precision,
        overall_recall,
        overall_f1
    ) = calculate_metrics(
        overall_tp,
        overall_fp,
        overall_fn
    )

    if total_elapsed_time > 0:
        overall_fps = (
            overall_frames
            /
            total_elapsed_time
        )
    else:
        overall_fps = 0.0

    overall_result = {
        "sequence": "OVERALL",
        "frames": overall_frames,
        "tp": overall_tp,
        "fp": overall_fp,
        "fn": overall_fn,
        "precision": overall_precision,
        "recall": overall_recall,
        "f1": overall_f1,
        "elapsed_seconds": total_elapsed_time,
        "evaluation_fps": overall_fps,
    }

    save_results_csv(
        results,
        overall_result
    )

    print_final_summary(
        results,
        overall_result
    )


if __name__ == "__main__":
    main()