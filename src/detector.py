from ultralytics import RTDETR


class PersonDetector:

    def __init__(
        self,
        model_path="rtdetr-l.pt",
        confidence=0.5,
        image_size=480
    ):
        self.model = RTDETR(model_path)
        self.confidence = confidence
        self.image_size = image_size

    def detect(self, frame):

        results = self.model(
            frame,
            imgsz=self.image_size,
            verbose=False
        )

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                # Keep only person class
                if class_id != 0:
                    continue

                if confidence < self.confidence:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                detections.append({
                    "bbox": (
                        x1,
                        y1,
                        x2,
                        y2
                    ),
                    "confidence": confidence
                })

        return detections

    def detect_for_tracking(self, frame):

        detections = self.detect(frame)

        tracking_detections = []

        for detection in detections:

            x1, y1, x2, y2 = (
                detection["bbox"]
            )

            confidence = (
                detection["confidence"]
            )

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