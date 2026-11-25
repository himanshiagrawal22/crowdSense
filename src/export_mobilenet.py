import torch
import openvino as ov
from pathlib import Path

from deep_sort_realtime.embedder.embedder_pytorch import (
    MobileNetv2_Embedder,
    INPUT_WIDTH
)


torch.set_num_threads(4)

# Load original DeepSORT MobileNet model
embedder = MobileNetv2_Embedder(
    gpu=False,
    half=False
)

model = embedder.model
model.eval()

# Example input
example_input = torch.randn(
    1, 3, INPUT_WIDTH, INPUT_WIDTH
)

print("Converting MobileNetV2 to OpenVINO...")

with torch.inference_mode():

    ov_model = ov.convert_model(
        model,
        example_input=example_input
    )

# Allow dynamic batch size
ov_model.reshape(
    [-1, 3, INPUT_WIDTH, INPUT_WIDTH]
)

# Output directory
output_dir = (
    Path(__file__).resolve().parent
    / "mobilenet_openvino_model"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

model_path = output_dir / "mobilenet.xml"

ov.save_model(
    ov_model,
    str(model_path),
    compress_to_fp16=False
)

print("Export successful!")
print(f"Model saved at: {model_path}")