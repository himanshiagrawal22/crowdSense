
# CrowdSense – Intelligent Crowd Monitoring and Safe Navigation

CrowdSense is an AI-powered crowd monitoring and navigation system designed to analyze crowd density, track individual movement, identify potentially risky zones, and recommend safer navigation routes.

The system integrates RT-DETR, DeepSORT, OpenVINO, zone-based risk analysis, and dynamic A* pathfinding into an interactive web dashboard.

## Key Features

- RT-DETR-based person detection
- DeepSORT-based persistent person tracking
- OpenVINO-optimized model inference
- MobileNetV2 appearance feature extraction
- Experimental INT8 model quantization
- Individual movement and trajectory analysis
- Zone-based crowd density estimation
- Dynamic congestion and risk assessment
- Person-level risk analysis
- Safer movement direction recommendations
- Crowd-aware A* route planning
- Dynamic route recalculation
- Interactive Flask dashboard
- FPS, latency, and internal performance monitoring

## System Architecture

```mermaid
flowchart TD
    A[Video or Camera Input] --> B[Frame Processing]
    B --> C[RT-DETR Person Detection]
    C --> D[DeepSORT Tracking]
    E[OpenVINO MobileNetV2] --> D
    D --> F[Trajectory and Speed Analysis]
    F --> G[Zone-Based Crowd Analysis]
    G --> H[Dynamic Risk Assessment]
    H --> I[Safer Direction Recommendation]
    H --> J[A* Dynamic Route Planning]
    I --> K[Flask Dashboard]
    J --> K
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Object Detection | RT-DETR |
| Person Tracking | DeepSORT |
| Feature Extraction | MobileNetV2 |
| Inference Optimization | OpenVINO |
| Model Quantization | NNCF |
| Image Processing | OpenCV |
| Numerical Processing | NumPy, SciPy |
| Deep Learning | PyTorch, Torchvision |
| Data Analysis | Pandas |
| Navigation | A* Algorithm |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Version Control | Git and GitHub |

## Core Project Structure

```text
CrowdSense/
├── dashboard/
│   ├── app.py
│   ├── static/
│   └── templates/
├── src/
│   ├── detector.py
│   ├── tracker.py
│   ├── trajectory.py
│   ├── zones.py
│   ├── risk.py
│   ├── person_risk.py
│   ├── navigation.py
│   ├── dynamic_routing.py
│   ├── map_config.py
│   ├── openvino_embedder.py
│   ├── export_mobilenet.py
│   ├── quantize_mobilenet.py
│   └── benchmark_embedder_gpu.py
├── data/
├── requirements.txt
├── results_summary.md
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/himanshiagrawal22/crowdSense.git
cd crowdSense
```

### 2. Create a Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
python -m pip check
```

## Model Preparation

Generated model files and large video uploads are excluded from version control to keep the repository lightweight.

### 1. Prepare RT-DETR

Obtain the pretrained RT-DETR-L weights and place
`rtdetr-l.pt` in the project root.

Export the model to OpenVINO:

```powershell
python -c "from ultralytics import RTDETR; RTDETR('rtdetr-l.pt').export(format='openvino', imgsz=640)"
```

Place the generated `rtdetr-l_openvino_model` directory inside `dashboard/`.

The detector supports configurable model paths and input resolutions through environment variables.

```powershell
$env:RTDETR_MODEL_PATH="dashboard/rtdetr-l_openvino_model"
$env:RTDETR_IMGSZ="640"
```

The detector automatically adjusts its requested resolution when a fixed OpenVINO input shape is detected.

### 2. Export MobileNetV2 to OpenVINO

From the project root, run:

```bash
python src/export_mobilenet.py
```

Generated files:

```text
src/mobilenet_openvino_model/
├── mobilenet.xml
└── mobilenet.bin
```

The exported FP32 model supports dynamic batch sizes.

### 3. Experimental INT8 Quantization

Ensure the FP32 MobileNetV2 model and RT-DETR OpenVINO model are available.

Place a suitable crowd video at:

```text
data/crowd.mp4
```

Run:

```bash
python src/quantize_mobilenet.py
```

The script extracts person crops from separate calibration and testing frames, performs INT8 quantization, and compares FP32 and INT8 embedding performance.

Generated files:

```text
src/mobilenet_int8_model/
├── mobilenet.xml
└── mobilenet.bin
```

The original FP32 model remains unchanged.

INT8 quantization is experimental and requires further tracking accuracy validation. FP32 is recommended as the reference configuration.

Check the model selection in `src/openvino_embedder.py` before running the dashboard.

## Running the Application

Activate the virtual environment and ensure all required model files are available.

```powershell
cd dashboard
python app.py
```

Open the following URL in a browser:

http://127.0.0.1:5000

Use the dashboard to analyze crowd videos, monitor tracking information, inspect zone risk levels, and view navigation recommendations.

## Crowd Risk Analysis

The system evaluates crowd conditions using:

- Zone occupancy
- Configured zone capacity
- Individual movement speed
- Crowd congestion
- Person-level movement information

Zones are classified into different risk levels:

- LOW
- MEDIUM
- HIGH

These classifications support safer movement recommendations and dynamic route planning.

## Intelligent Navigation

CrowdSense uses a configured venue graph and the A* pathfinding algorithm to calculate crowd-aware routes.

Risk-based traversal costs allow the system to prefer less congested areas and recalculate routes when crowd conditions change.

The navigation module uses a configured venue map rather than automatically generating maps of unknown locations.

## Performance Optimization

The following techniques are implemented or experimentally evaluated:

- RT-DETR OpenVINO conversion
- MobileNetV2 OpenVINO conversion
- Batch-based appearance embedding inference
- CPU thread optimization
- Asynchronous video processing
- Experimental INT8 quantization
- Detailed DeepSORT performance profiling

## Experimental Results

MobileNetV2 embedding inference benchmark using 100 person crops on an Intel Core i3-1115G4 processor:

| Metric | Result |
|---|---:|
| FP32 Inference Latency | 677.39 ms |
| INT8 Inference Latency | 188.71 ms |
| Inference Speedup | 3.59x |
| Latency Reduction | 72.14% |
| Mean Cosine Similarity | 0.8712 |
| Minimum Cosine Similarity | 0.6392 |

These results represent appearance embedding inference performance, not the complete application speedup.

The observed embedding similarity does not meet the quantization script's acceptance threshold of 0.98. Additional tracking evaluation is required before adopting INT8 as the default configuration.

## Applications

- Public event crowd monitoring
- Railway station crowd analysis
- Festival crowd management
- Shopping mall monitoring
- Stadium crowd monitoring
- Emergency navigation research

## Current Limitations

- Single-camera monitoring
- Tracking challenges during severe occlusion
- Pixel-based movement speed estimation
- Configured venue maps and zone capacities
- Hardware-dependent processing performance
- Further INT8 tracking accuracy validation required
- Fresh installation and deployment reproducibility require additional testing

CrowdSense is an academic research prototype and is not a certified emergency evacuation or public safety system.

## Future Scope

- Multi-camera crowd monitoring
- Adaptive crowd risk thresholds
- Perspective-corrected movement estimation
- Dynamic venue map integration
- Improved tracking in dense crowds
- GPU-based inference acceleration
- Large-scale deployment and safety validation

## Project Objective

The objective of CrowdSense is to combine intelligent crowd monitoring, individual tracking, dynamic risk assessment, and crowd-aware navigation into a unified decision-support system.
