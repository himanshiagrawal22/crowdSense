
from pathlib import Path

from ultralytics import RTDETR


class PersonDetector:

    def __init__(
        self,
        model_path="rtdetr-l.pt",
        confidence=0.5,
        image_size=320
    ):
        self.confidence = confidence
        self.image_size = image_size

        # Resolve relative model paths from project root.
        project_root = Path(__file__).resolve().parent.parent
        model_path = Path(model_path)

        if not model_path.is_absolute():
            model_path = project_root / model_path

        if not model_path.exists():
            raise FileNotFoundError(
                f"Detection model not found: {model_path}"
            )

        self.model_path = str(model_path)

        # OpenVINO exported RT-DETR models can be
        # loaded through the Ultralytics interface.
        self.model = RTDETR(self.model_path)

        self.device = "cpu"

        print(
            f"[Detector] Model: {self.model_path}"
        )
        print(
            f"[Detector] Confidence: {self.confidence}"
        )
        print(
            f"[Detector] Image size: {self.image_size}"
        )

    def detect(self, frame):

        if frame is None:
            return []

        results = self.model.predict(
            source=frame,
            imgsz=self.image_size,
            conf=self.confidence,
            classes=[0],
            device=self.device,
            verbose=False
        )

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls[0])
                score = float(box.conf[0])

                if class_id != 0:
                    continue

                if score < self.confidence:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                if x2 <= x1 or y2 <= y1:
                    continue

                detections.append({
                    "bbox": (
                        x1,
                        y1,
                        x2,
                        y2
                    ),
                    "confidence": score
                })

        return detections

    def detect_for_tracking(self, frame):

        detections = self.detect(frame)

        tracking_detections = []

        for detection in detections:

            x1, y1, x2, y2 = detection["bbox"]

            confidence = detection["confidence"]

            width = x2 - x1
            height = y2 - y1

            tracking_detections.append(
                (
                    [
                        x1,
                        y1,
                        width,
                        height
                    ],
                    confidence,
                    "person"
                )
            )

        return tracking_detections
