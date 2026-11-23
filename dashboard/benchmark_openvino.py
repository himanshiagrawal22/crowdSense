import cv2
import time
from ultralytics import RTDETR

MODEL_PATH = "../src/rtdetr-l_openvino_model"

# Capture one camera frame
cap = cv2.VideoCapture(0)

ok, frame = cap.read()
cap.release()

if not ok:
    raise RuntimeError("Camera frame capture failed")

# Load OpenVINO model
model = RTDETR(MODEL_PATH)

# Warm-up
print("Warming up OpenVINO model...")

model.predict(
    frame,
    imgsz=320,
    conf=0.5,
    classes=[0],
    device="cpu",
    verbose=False
)

# Benchmark
times = []
counts = []

for i in range(10):
    start = time.perf_counter()

    results = model.predict(
        frame,
        imgsz=320,
        conf=0.5,
        classes=[0],
        device="cpu",
        verbose=False
    )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    times.append(elapsed_ms)
    counts.append(len(results[0].boxes))

    print(
        f"Run {i + 1}: "
        f"{elapsed_ms:.1f} ms | "
        f"Persons: {counts[-1]}"
    )

average_ms = sum(times) / len(times)

print("\n===== OpenVINO Benchmark =====")
print(f"Average detection: {average_ms:.1f} ms")
print(f"Minimum: {min(times):.1f} ms")
print(f"Maximum: {max(times):.1f} ms")
print(f"Approx FPS: {1000 / average_ms:.2f}")
print(f"Person counts: {counts}")