from ultralytics import RTDETR


class PersonDetector:
    def __init__(self, model_path="rtdetr-l.pt", confidence=0.5):
        # Load pretrained RT-DETR model
        self.model = RTDETR(model_path)
        self.confidence = confidence

    def detect(self, frame):
        results = self.model(frame, verbose=False)

        detections = []

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                # COCO class 0 = person
                if class_id != 0:
                    continue

                if confidence < self.confidence:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "confidence": confidence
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
                    [x1, y1, width, height],
                    confidence,
                    "person"
                )
            )

        return tracking_detections