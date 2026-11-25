
import time
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import openvino as ov
import nncf
from ultralytics import RTDETR


# ==========================================
# PATH CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

FP32_MODEL = (
    ROOT / "src" / "mobilenet_openvino_model"
    / "mobilenet.xml"
)

INT8_MODEL = (
    ROOT / "src" / "mobilenet_int8_model"
    / "mobilenet.xml"
)

VIDEO_PATH = ROOT / "data" / "crowd.mp4"

DETECTOR_PATH = (
    ROOT / "dashboard" / "rtdetr-l_openvino_model"
)

if not DETECTOR_PATH.exists():
    DETECTOR_PATH = (
        ROOT / "src" / "rtdetr-l_openvino_model"
    )

CALIBRATION_SIZE = 100
TEST_SIZE = 100
BATCH_SIZE = 32
REPEATS = 3

core = ov.Core()

model = core.read_model(str(FP32_MODEL))

shape = model.input(0).partial_shape

HEIGHT = shape[2].get_length()
WIDTH = shape[3].get_length()

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


# ==========================================
# PREPROCESSING
# ==========================================

def preprocess(crop):

    crop = cv2.resize(crop, (WIDTH, HEIGHT))

    crop = cv2.cvtColor(
        crop, cv2.COLOR_BGR2RGB
    )

    crop = crop.astype(np.float32) / 255.0

    crop = (crop - MEAN) / STD

    crop = crop.transpose(2, 0, 1)

    return np.ascontiguousarray(
        crop, dtype=np.float32
    )


# ==========================================
# EXTRACT REAL PERSON CROPS
# ==========================================

def collect_samples():

    print("\nLoading RT-DETR detector...", flush=True)

    detector = RTDETR(str(DETECTOR_PATH))

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Unable to open crowd.mp4")

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:
        cap.release()
        raise RuntimeError("Invalid video frame count")

    frame_positions = np.unique(
        np.linspace(
            0,
            total_frames - 1,
            min(40, total_frames),
            dtype=int
        )
    )

    calibration = []
    testing = []

    rng = np.random.default_rng(42)

    try:

        for index, position in enumerate(frame_positions):

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(position)
            )

            success, frame = cap.read()

            if not success:
                continue

            result = detector.predict(
                frame,
                imgsz=640,
                conf=0.15,
                classes=[0],
                device="cpu",
                verbose=False
            )[0]

            if result.boxes is None:
                continue

            boxes = (
                result.boxes.xyxy
                .cpu()
                .numpy()
                .astype(int)
            )

            rng.shuffle(boxes)

            # Separate calibration and test frames
            is_test = index % 3 == 0

            target = testing if is_test else calibration

            limit = TEST_SIZE if is_test else CALIBRATION_SIZE

            h, w = frame.shape[:2]

            for x1, y1, x2, y2 in boxes[:15]:

                if len(target) >= limit:
                    break

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                if x2 - x1 < 10 or y2 - y1 < 20:
                    continue

                crop = frame[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                target.append(preprocess(crop))

            print(
                f"Calibration: {len(calibration)}/"
                f"{CALIBRATION_SIZE} | "
                f"Testing: {len(testing)}/{TEST_SIZE}",
                flush=True
            )

            if (
                len(calibration) >= CALIBRATION_SIZE
                and len(testing) >= TEST_SIZE
            ):
                break

    finally:
        cap.release()

    if len(calibration) < 32 or len(testing) < 32:
        raise RuntimeError(
            "Not enough valid person crops."
        )

    return calibration, testing


# ==========================================
# INT8 QUANTIZATION
# ==========================================

def quantize(calibration):

    print("\nStarting INT8 quantization...", flush=True)

    dataset = nncf.Dataset(
        calibration,
        lambda sample: np.expand_dims(sample, axis=0)
    )

    quantized_model = nncf.quantize(
        model,
        dataset,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=len(calibration)
    )

    INT8_MODEL.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    ov.save_model(
        quantized_model,
        str(INT8_MODEL),
        compress_to_fp16=False
    )

    print("\nINT8 model saved:")
    print(INT8_MODEL)


# ==========================================
# BENCHMARK
# ==========================================

def benchmark(model_path, samples, name):

    print(f"\nBenchmarking {name}...", flush=True)

    compiled = core.compile_model(
        str(model_path),
        "CPU",
        {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_NUM_THREADS": 4,
            "INFERENCE_PRECISION_HINT": "f32"
        }
    )

    request = compiled.create_infer_request()

    batches = [
        np.stack(samples[i:i + BATCH_SIZE])
        for i in range(0, len(samples), BATCH_SIZE)
    ]

    # Warmup
    for batch in batches:
        request.infer({0: batch})

    timings = []

    for run in range(REPEATS):

        start = time.perf_counter()

        for batch in batches:
            request.infer({0: batch})

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        timings.append(elapsed)

        print(
            f"Run {run + 1}: {elapsed:.2f} ms",
            flush=True
        )

    # Collect embeddings separately from timing
    embeddings = []

    for batch in batches:

        request.infer({0: batch})

        output = request.get_output_tensor(0).data.copy()

        embeddings.append(
            output.reshape(len(batch), -1)
        )

    average = sum(timings) / len(timings)

    print(f"Average: {average:.2f} ms")
    print(f"Median : {median(timings):.2f} ms")

    return average, np.concatenate(embeddings)


# ==========================================
# EMBEDDING SIMILARITY
# ==========================================

def cosine_similarity(a, b):

    numerator = np.sum(a * b, axis=1)

    denominator = (
        np.linalg.norm(a, axis=1)
        * np.linalg.norm(b, axis=1)
    )

    return numerator / np.maximum(
        denominator, 1e-8
    )


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 55)
    print("CROWDSENSE - INT8 OPTIMIZATION")
    print("=" * 55)

    print("NNCF version:", nncf.__version__)
    print("Model input:", HEIGHT, WIDTH)
    print("Video:", VIDEO_PATH)

    calibration, testing = collect_samples()

    quantize(calibration)

    fp32_time, fp32_embeddings = benchmark(
        FP32_MODEL,
        testing,
        "FP32"
    )

    int8_time, int8_embeddings = benchmark(
        INT8_MODEL,
        testing,
        "INT8"
    )

    similarity = cosine_similarity(
        fp32_embeddings,
        int8_embeddings
    )

    speedup = fp32_time / int8_time

    reduction = (
        (fp32_time - int8_time)
        / fp32_time
    ) * 100

    print("\n" + "=" * 55)
    print("FINAL COMPARISON")
    print("=" * 55)

    print(f"Test persons       : {len(testing)}")
    print(f"FP32 latency       : {fp32_time:.2f} ms")
    print(f"INT8 latency       : {int8_time:.2f} ms")
    print(f"Speedup            : {speedup:.2f}x")
    print(f"Latency reduction  : {reduction:.2f}%")
    print(f"Mean similarity    : {similarity.mean():.4f}")
    print(f"Minimum similarity : {similarity.min():.4f}")

    print("=" * 55)

    if reduction >= 20 and similarity.mean() >= 0.98:
        print("RESULT: INT8 is a candidate for dashboard testing.")
    else:
        print("RESULT: Retain FP32 for now.")

    print("Existing FP32 model has not been modified.")


if __name__ == "__main__":
    main()
