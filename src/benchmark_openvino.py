import cv2
import time

from ultralytics import RTDETR


MODEL_PATH = "rtdetr-l_openvino_model"
VIDEO_PATH = "../data/crowd.mp4"

IMAGE_SIZE = 320
TEST_FRAMES = 50


print("Loading OpenVINO RT-DETR model...")

model = RTDETR(MODEL_PATH)

print("Model loaded.")


cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Could not open video: {VIDEO_PATH}"
    )


total_inference_time = 0.0
processed_frames = 0


# ------------------------------------------------------------
# Warm-up
# ------------------------------------------------------------

print("Running warm-up...")

for _ in range(3):

    success, frame = cap.read()

    if not success:
        break

    model(
        frame,
        imgsz=IMAGE_SIZE,
        verbose=False
    )


print("Starting benchmark...")


# ------------------------------------------------------------
# Benchmark
# ------------------------------------------------------------

while processed_frames < TEST_FRAMES:

    success, frame = cap.read()

    if not success:
        break


    start_time = time.perf_counter()

    results = model(
        frame,
        imgsz=IMAGE_SIZE,
        verbose=False
    )

    end_time = time.perf_counter()


    inference_time = (
        end_time - start_time
    )

    total_inference_time += (
        inference_time
    )

    processed_frames += 1


cap.release()


# ------------------------------------------------------------
# Results
# ------------------------------------------------------------

if processed_frames > 0:

    average_time = (
        total_inference_time
        / processed_frames
    )

    average_fps = (
        1.0 / average_time
        if average_time > 0
        else 0.0
    )


    print(
        "\n======================================"
    )

    print(
        "       OPENVINO RT-DETR BENCHMARK"
    )

    print(
        "======================================"
    )

    print(
        f"Inference Resolution: {IMAGE_SIZE}"
    )

    print(
        f"Frames Tested: {processed_frames}"
    )

    print(
        f"Average Detection Latency: "
        f"{average_time * 1000:.2f} ms"
    )

    print(
        f"Average Detection FPS: "
        f"{average_fps:.2f}"
    )

    print(
        "======================================"
    )