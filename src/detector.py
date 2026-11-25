
import os
from pathlib import Path

import openvino as ov
from ultralytics import RTDETR


class PersonDetector:

    def __init__(
        self,
        model_path="rtdetr-l.pt",
        confidence=0.5,
        image_size=320
    ):

        self.confidence = confidence

        self.image_size = int(
            os.getenv("RTDETR_IMGSZ", str(image_size))
        )

        if self.image_size <= 0:
            raise ValueError(
                "Image size must be positive"
            )

        if self.image_size % 32 != 0:
            raise ValueError(
                "Image size must be divisible by 32"
            )

        project_root = Path(
            __file__
        ).resolve().parent.parent

        # Configurable model path
        model_path = os.getenv(
            "RTDETR_MODEL_PATH",
            str(model_path)
        )

        model_path = Path(model_path)

        if not model_path.is_absolute():
            model_path = project_root / model_path

        if not model_path.exists():
            raise FileNotFoundError(
                f"Detection model not found: {model_path}"
            )

        self.model_path = str(model_path)

        self.device = "cpu"

        # ==========================================
        # OPENVINO INPUT SHAPE CHECK
        # ==========================================

        if model_path.is_dir():

            xml_files = list(
                model_path.glob("*.xml")
            )

        elif model_path.suffix.lower() == ".xml":

            xml_files = [model_path]

        else:

            xml_files = []

        if len(xml_files) == 1:

            core = ov.Core()

            ov_model = core.read_model(
                str(xml_files[0])
            )

            input_shape = (
                ov_model.input(0).partial_shape
            )

            print(
                f"[Detector] OpenVINO input: {input_shape}"
            )

            if (
                input_shape.rank.is_static
                and input_shape.rank.get_length() == 4
                and input_shape[2].is_static
                and input_shape[3].is_static
            ):

                fixed_height = (
                    input_shape[2].get_length()
                )

                fixed_width = (
                    input_shape[3].get_length()
                )

                if (
                    self.image_size != fixed_height
                    or self.image_size != fixed_width
                ):

                    print(
                        "[Detector] Fixed input shape detected."
                    )

                    print(
                        f"[Detector] Requested: "
                        f"{self.image_size}"
                    )

                    print(
                        f"[Detector] Required: "
                        f"{fixed_height}x{fixed_width}"
                    )

                    if fixed_height == fixed_width:

                        self.image_size = fixed_height

                    else:

                        self.image_size = (
                            fixed_height,
                            fixed_width
                        )

                    print(
                        "[Detector] Using model resolution."
                    )

        # ==========================================
        # LOAD MODEL
        # ==========================================

        self.model = RTDETR(self.model_path)

        print("\n" + "=" * 55)

        print("[Detector] RT-DETR initialized")

        print(
            f"Model      : {self.model_path}"
        )

        print(
            f"Confidence : {self.confidence}"
        )

        print(
            f"Image Size : {self.image_size}"
        )

        print(
            f"Device     : {self.device}"
        )

        print("=" * 55 + "\n")

    # ==========================================
    # PERSON DETECTION
    # ==========================================

    def detect(self, frame):

        if frame is None or frame.size == 0:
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

    # ==========================================
    # DEEPSORT COMPATIBLE DETECTIONS
    # ==========================================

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
