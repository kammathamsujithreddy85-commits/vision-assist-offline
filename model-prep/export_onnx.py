import os
import shutil
from ultralytics import YOLO

# 1. Download pretrained YOLOv8n (Nano) weights (~6.2 MB)
model = YOLO("yolov8n.pt")

# 2. Export to static 320x320 ONNX format for mobile & browser inference
exported_path = model.export(
    format="onnx",
    imgsz=320,
    simplify=True,
    opset=17
)

# 3. Copy the exported model into your web app's models folder
destination = os.path.join("www", "models", "yolov8n_320.onnx")
shutil.copy(exported_path, destination)
print(f"Success! Model saved to: {destination}")