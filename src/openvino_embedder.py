
import os
import time
import cv2
import numpy as np
import openvino as ov

from pathlib import Path
from deep_sort_realtime.embedder.embedder_pytorch import INPUT_WIDTH


class OpenVINOEmbedder:

    def __init__(self):

        # Model selection: FP32 / INT8
        self.model_type = os.getenv(
            "OV_EMBEDDER_MODEL", "fp32"
        ).strip().lower()

        if self.model_type not in ("fp32", "int8"):
            raise ValueError(
                "OV_EMBEDDER_MODEL must be fp32 or int8"
            )

        base_path = Path(__file__).resolve().parent

        fp32_path = (
            base_path
            / "mobilenet_openvino_model"
            / "mobilenet.xml"
        )

        int8_path = (
            base_path
            / "mobilenet_int8_model"
            / "mobilenet.xml"
        )

        if self.model_type == "int8":

            model_path = int8_path

            if not model_path.exists():

                print(
                    "[OpenVINO] INT8 model not found. "
                    "Falling back to FP32."
                )

                self.model_type = "fp32"
                model_path = fp32_path

        else:

            model_path = fp32_path

        if not model_path.exists():

            raise FileNotFoundError(
                f"MobileNet model not found: {model_path}"
            )

        self.core = ov.Core()

        # CPU configuration
        self.cpu_threads = int(
            os.getenv("OV_THREADS", "4")
        )

        self.batch_size = int(
            os.getenv("OV_BATCH_SIZE", "32")
        )

        self.precision = os.getenv(
            "OV_PRECISION", "auto"
        ).lower()

        if self.cpu_threads < 1 or self.batch_size < 1:

            raise ValueError(
                "Thread count and batch size must be positive"
            )

        capabilities = self.core.get_property(
            "CPU",
            "OPTIMIZATION_CAPABILITIES"
        )

        print(
            f"[OpenVINO] CPU capabilities: {capabilities}"
        )

        # Precision selection
        if self.model_type == "int8":

            self.precision = "f32"

        elif self.precision == "auto":

            if "BF16" in capabilities:

                self.precision = "bf16"

            else:

                self.precision = "f32"

        if self.precision not in ("f32", "bf16", "f16"):

            raise ValueError(
                f"Invalid precision: {self.precision}"
            )

        config = {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_NUM_THREADS": self.cpu_threads,
            "INFERENCE_PRECISION_HINT": self.precision,
            "NUM_STREAMS": 1
        }

        # Compile model with fallback
        try:

            self.model = self.core.compile_model(
                str(model_path),
                "CPU",
                config
            )

        except RuntimeError as error:

            if self.model_type == "int8":

                print(
                    f"[OpenVINO] INT8 compilation failed: {error}"
                )

                print(
                    "[OpenVINO] Falling back to FP32 model."
                )

                self.model_type = "fp32"
                model_path = fp32_path

            elif self.precision == "f32":

                raise

            else:

                print(
                    "[OpenVINO] Precision configuration failed. "
                    "Falling back to FP32."
                )

            self.precision = "f32"

            config["INFERENCE_PRECISION_HINT"] = "f32"

            self.model = self.core.compile_model(
                str(model_path),
                "CPU",
                config
            )

        self.model_path = model_path

        self.output_layer = self.model.output(0)

        # Reusable inference request
        self.infer_request = (
            self.model.create_infer_request()
        )

        # Image normalization
        self.mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32
        )

        self.std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32
        )

        self.scale = 1.0 / (
            255.0 * self.std
        )

        self.bias = (
            -self.mean / self.std
        )

        # Reusable input buffer
        self.input_buffer = np.empty(
            (
                self.batch_size,
                3,
                INPUT_WIDTH,
                INPUT_WIDTH
            ),
            dtype=np.float32
        )

        self.call_count = 0

        # Disable continuous terminal logging by default
        self.profile = False

        self.last_timings = {}

        print("\n" + "=" * 55)

        print("[OpenVINO] MobileNetV2 initialized")

        print(
            f"Model Type     : {self.model_type.upper()}"
        )

        print(
            f"Model Path     : {self.model_path}"
        )

        print(
            f"CPU Threads    : {self.cpu_threads}"
        )

        print(
            f"Batch Size     : {self.batch_size}"
        )

        print(
            f"Precision Hint : {self.precision}"
        )

        print("=" * 55 + "\n")

        # Warmup
        dummy_image = np.zeros(
            (
                INPUT_WIDTH,
                INPUT_WIDTH,
                3
            ),
            dtype=np.uint8
        )

        self.profile = False

        self.predict(
            [dummy_image] * self.batch_size
        )

        # Optional profiling using environment variable
        self.profile = (
            os.getenv("OV_PROFILE", "0") == "1"
        )

        self.call_count = 0

        print(
            f"[OpenVINO] Profiling: "
            f"{'ON' if self.profile else 'OFF'}"
        )

        print("[OpenVINO] Warmup completed")

    # Image preprocessing
    def preprocess(self, image):

        if image is None or image.size == 0:

            image = np.zeros(
                (
                    INPUT_WIDTH,
                    INPUT_WIDTH,
                    3
                ),
                dtype=np.uint8
            )

        # Resize image
        image = cv2.resize(
            image,
            (
                INPUT_WIDTH,
                INPUT_WIDTH
            )
        )

        # BGR to RGB
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Convert to float32
        image = image.astype(
            np.float32
        )

        # In-place normalization
        np.multiply(
            image,
            self.scale,
            out=image
        )

        np.add(
            image,
            self.bias,
            out=image
        )

        # HWC to CHW
        image = np.transpose(
            image,
            (2, 0, 1)
        )

        return image

    # Batch embedding inference
    def predict(self, images):

        if len(images) == 0:

            self.last_timings = {}

            return []

        self.call_count += 1

        total_start = time.perf_counter()

        features = []

        preprocessing_time = 0.0
        inference_time = 0.0
        output_time = 0.0
        batch_count = 0

        for start in range(
            0,
            len(images),
            self.batch_size
        ):

            batch = images[
                start:start + self.batch_size
            ]

            current_batch_size = len(batch)

            batch_count += 1

            # Reuse allocated memory
            inputs = self.input_buffer[
                :current_batch_size
            ]

            # Preprocessing
            preprocess_start = time.perf_counter()

            for index, image in enumerate(batch):

                inputs[index] = self.preprocess(image)

            preprocessing_time += (
                time.perf_counter()
                - preprocess_start
            ) * 1000.0

            # OpenVINO inference
            inference_start = time.perf_counter()

            results = self.infer_request.infer(
                {0: inputs}
            )

            inference_time += (
                time.perf_counter()
                - inference_start
            ) * 1000.0

            # Feature extraction
            output_start = time.perf_counter()

            outputs = results[
                self.output_layer
            ]

            features.extend(
                outputs.copy()
            )

            output_time += (
                time.perf_counter()
                - output_start
            ) * 1000.0

        total_time = (
            time.perf_counter()
            - total_start
        ) * 1000.0

        other_time = max(
            0.0,
            total_time
            - preprocessing_time
            - inference_time
            - output_time
        )

        # Preserve timing data for other modules
        self.last_timings = {
            "images": len(images),
            "batches": batch_count,
            "preprocessing_ms": preprocessing_time,
            "inference_ms": inference_time,
            "output_ms": output_time,
            "other_ms": other_time,
            "total_ms": total_time
        }

        # Print detailed performance only when enabled
        if self.profile:

            print("\n" + "=" * 55)

            print(
                "[OpenVINO Embedding Performance]"
            )

            print(
                f"Model Type      : {self.model_type.upper()}"
            )

            print(
                f"Images          : {len(images)}"
            )

            print(
                f"Batches         : {batch_count}"
            )

            print(
                f"Batch Size      : {self.batch_size}"
            )

            print(
                f"CPU Threads     : {self.cpu_threads}"
            )

            print(
                f"Precision Hint  : {self.precision}"
            )

            print("-" * 55)

            print(
                f"Preprocessing   : "
                f"{preprocessing_time:.2f} ms"
            )

            print(
                f"Model Inference : "
                f"{inference_time:.2f} ms"
            )

            print(
                f"Output Handling : "
                f"{output_time:.2f} ms"
            )

            print(
                f"Other Overhead  : "
                f"{other_time:.2f} ms"
            )

            print("-" * 55)

            print(
                f"Total Embedding : "
                f"{total_time:.2f} ms"
            )

            print(
                f"Time Per Person : "
                f"{total_time / len(images):.2f} ms"
            )

            print("=" * 55 + "\n")

        return features
