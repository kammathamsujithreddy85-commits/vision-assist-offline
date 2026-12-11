import time
import numpy as np
import onnxruntime as ort

model_path = os.path.join("www", "models", "yolov8n_320.onnx") if False else "www/models/yolov8n_320.onnx"

# Load ONNX model on CPU
session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
print("Input shape:", session.get_inputs()[0].shape)
print("Output shape:", session.get_outputs()[0].shape)

# Dummy 320x320 RGB image tensor (1, 3, 320, 320)
dummy_input = np.random.rand(1, 3, 320, 320).astype(np.float32)

# Warm-up run
session.run(None, {input_name: dummy_input})

# Measure inference latency across 20 runs
latencies = []
for _ in range(20):
    start = time.perf_counter()
    session.run(None, {input_name: dummy_input})
    latencies.append((time.perf_counter() - start) * 1000)

print(f"Average CPU Inference Latency: {np.mean(latencies):.2f} ms")
print(f"P95 CPU Inference Latency:     {np.percentile(latencies, 95):.2f} ms")