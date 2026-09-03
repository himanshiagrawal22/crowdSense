# CrowdSense Evaluation Summary

## 1. RT-DETR Detection Evaluation

Dataset:
MOT17 ablation sequences

Sequences:
- MOT17-02-FRCNN
- MOT17-04-FRCNN
- MOT17-05-FRCNN
- MOT17-09-FRCNN
- MOT17-10-FRCNN
- MOT17-11-FRCNN
- MOT17-13-FRCNN

Total evaluated frames: 2652

Configuration:
- Model: RT-DETR-L
- Image size: 480
- Confidence threshold: 0.4
- IoU matching threshold: 0.5

Overall results:
- Precision: 0.8347
- Recall: 0.4188
- F1-score: 0.5578
- Evaluation throughput: 1.5404 FPS

Important:
These are custom IoU@0.5 Precision/Recall/F1 results.
They are not mAP values and are not official MOT17 benchmark scores.

---

## 2. RT-DETR + DeepSORT Tracking Evaluation

Evaluation tool:
TrackEval

Dataset:
Seven annotated MOT17 ablation sequences

Total evaluated frames: 2652

Combined tracking results:
- HOTA: 38.423%
- DetA: 32.985%
- AssA: 45.250%
- MOTA: 34.613%
- MOTP: 80.313%
- IDF1: 42.893%
- ID Switches: 263
- Fragmentations: 644
- Tracking Precision (CLR_Pr): 86.966%
- Tracking Recall (CLR_Re): 41.290%

Tracking statistics:
- Tracker detections: 25586
- Ground-truth detections: 53890
- Tracker IDs: 289
- Ground-truth IDs: 339

---

## 3. Controlled CrowdSense Logic Verification

Zone-risk evaluation:
- 7/7 controlled cases passed

Person-specific risk:
- 4/4 controlled cases passed

Movement-aware safe direction:
- 5/5 controlled cases passed

Crowd-aware A* navigation:

Low-risk scenario:
A -> B -> C -> Exit
Cost = 6.0

High-risk B/C scenario:
A -> D -> E -> Exit
Cost = 8.0

Dynamic rerouting:
Initial route:
A -> B -> C -> Exit

After Zone B and Zone C changed to HIGH:
A -> D -> E -> Exit

Rerouted = True

Important:
These are controlled rule-consistency tests and should not be described
as real-world accuracy measurements.

---

## 4. Prototype Limitations

- Detection recall decreases in dense and heavily occluded scenes.
- CPU-only RT-DETR-L inference does not achieve high real-time FPS.
- Person-specific risk uses tracked motion direction and target-zone risk;
  no biometric or identity recognition is used.
- Camera zones are manually configured in the current prototype.
- Camera zones are mapped to predefined venue map nodes.
- Crowd-aware navigation operates on a configured floor-plan graph.
- The current prototype does not automatically infer unknown building maps.