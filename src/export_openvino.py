from ultralytics import RTDETR

model = RTDETR("rtdetr-l.pt")

model.export(
    format="openvino",
    imgsz=320
)

print("RT-DETR OpenVINO export completed.")