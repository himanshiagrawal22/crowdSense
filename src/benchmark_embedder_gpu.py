
import time
import numpy as np
import openvino as ov

from pathlib import Path
from statistics import median


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "mobilenet_openvino_model"
    / "mobilenet.xml"
)

core = ov.Core()

model = core.read_model(str(MODEL_PATH))

input_shape = model.input(0).partial_shape

height = input_shape[2].get_length()
width = input_shape[3].get_length()

BATCH_SIZE = 32
TOTAL_PERSONS = 100
REPEATS = 5

rng = np.random.default_rng(42)

inputs = rng.random(
    (TOTAL_PERSONS, 3, height, width),
    dtype=np.float32
)

results = {}


def benchmark(device, precision):

    print("\n" + "=" * 55)
    print(f"Device    : {device}")
    print(f"Precision : {precision}")
    print("=" * 55)

    config = {
        "PERFORMANCE_HINT": "LATENCY",
        "INFERENCE_PRECISION_HINT": precision
    }

    if device == "CPU":
        config["INFERENCE_NUM_THREADS"] = 4

    try:

        compiled_model = core.compile_model(
            str(MODEL_PATH),
            device,
            config
        )

        request = compiled_model.create_infer_request()

        batches = [
            inputs[start:start + BATCH_SIZE]
            for start in range(
                0, TOTAL_PERSONS, BATCH_SIZE
            )
        ]

        # Warmup all batch shapes
        for _ in range(2):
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
                f"Run {run + 1}: {elapsed:.2f} ms"
            )

        average = sum(timings) / len(timings)

        print("-" * 55)
        print(f"Average     : {average:.2f} ms")
        print(f"Median      : {median(timings):.2f} ms")
        print(f"Best        : {min(timings):.2f} ms")
        print(
            f"Per Person  : "
            f"{average / TOTAL_PERSONS:.2f} ms"
        )

        results[f"{device} {precision}"] = average

    except Exception as error:

        print(f"Benchmark failed: {error}")


print("Available Devices:", core.available_devices)

benchmark("CPU", "f32")

if "GPU" in core.available_devices:

    benchmark("GPU", "f32")
    benchmark("GPU", "f16")


print("\n" + "=" * 55)
print("FINAL BENCHMARK COMPARISON")
print("=" * 55)

for name, latency in sorted(
    results.items(),
    key=lambda item: item[1]
):

    print(f"{name:15}: {latency:.2f} ms")

if results:

    best = min(results, key=results.get)

    print("\nFastest Configuration:", best)

    if "CPU f32" in results:

        speedup = (
            results["CPU f32"] / results[best]
        )

        print(f"Speedup: {speedup:.2f}x")

