// www/js/app.js
// Runs YOLOv8n ONNX inference, draws overlays, and handles full-screen gestures

const MODEL_PATH = "./models/yolov8n_320.onnx";
const INPUT_SIZE = 320;
const CONF_THRESHOLD = 0.45;
const IOU_THRESHOLD = 0.45;
const TARGET_INTERVAL_MS = 280; // ~3.5 FPS to keep CPU/battery cool

let session = null;
let isNavigating = false;
let lastTapTime = 0;
let tapTimeout = null;

const video = document.getElementById("camera");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const statusBanner = document.getElementById("status-banner");
const metricsBanner = document.getElementById("metrics-banner");

// Offscreen canvas for fast 320x320 RGB preprocessing
const prepCanvas = document.createElement("canvas");
prepCanvas.width = INPUT_SIZE;
prepCanvas.height = INPUT_SIZE;
const prepCtx = prepCanvas.getContext("2d", { willReadFrequently: true });

async function initSystem() {
    try {
        statusBanner.textContent = "Loading offline AI model...";
        ort.env.wasm.wasmPaths = `${window.location.origin}/vendor/`;
        ort.env.wasm.numThreads = 1; // Reliable across desktop & Android WebView

        session = await ort.InferenceSession.create(MODEL_PATH, {
            executionProviders: ["wasm"]
        });

        statusBanner.textContent = "Starting camera...";
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } },
            audio: false
        });
        video.srcObject = stream;
        await video.play();

        overlay.width = video.videoWidth || 640;
        overlay.height = video.videoHeight || 480;

        isNavigating = true;
        statusBanner.textContent = "NAVIGATION ACTIVE (Double-tap to pause)";
        window.audioManager.speak("Navigation active. Double tap screen to pause.", true);
        detectionLoop();
    } catch (err) {
        console.error(err);
        statusBanner.textContent = `Init Error: ${err.message}`;
    }
}

function preprocessFrame() {
    prepCtx.drawImage(video, 0, 0, INPUT_SIZE, INPUT_SIZE);
    const { data } = prepCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
    const float32Data = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
    const area = INPUT_SIZE * INPUT_SIZE;

    for (let i = 0; i < area; i++) {
        const offset = i * 4;
        float32Data[i] = data[offset] / 255.0;             // R
        float32Data[area + i] = data[offset + 1] / 255.0;  // G
        float32Data[2 * area + i] = data[offset + 2] / 255.0; // B
    }
    return new ort.Tensor("float32", float32Data, [1, 3, INPUT_SIZE, INPUT_SIZE]);
}

function computeIoU(boxA, boxB) {
    const x1 = Math.max(boxA[0], boxB[0]);
    const y1 = Math.max(boxA[1], boxB[1]);
    const x2 = Math.min(boxA[2], boxB[2]);
    const y2 = Math.min(boxA[3], boxB[3]);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]);
    const areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]);
    return inter / (areaA + areaB - inter + 1e-6);
}

function postprocess(outputTensor) {
    const data = outputTensor.data; // Shape: [1, 84, 2100]
    const numAnchors = 2100;
    const numClasses = 80;
    const candidates = [];

    for (let i = 0; i < numAnchors; i++) {
        let maxScore = 0;
        let classId = -1;

        for (let c = 0; c < numClasses; c++) {
            const score = data[(4 + c) * numAnchors + i];
            if (score > maxScore) {
                maxScore = score;
                classId = c;
            }
        }

        if (maxScore >= CONF_THRESHOLD) {
            const cx = data[0 * numAnchors + i];
            const cy = data[1 * numAnchors + i];
            const w = data[2 * numAnchors + i];
            const h = data[3 * numAnchors + i];

            candidates.push({
                box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                score: maxScore,
                classId,
                label: window.COCO_CLASSES[classId] || "obstacle"
            });
        }
    }

    // Non-Maximum Suppression (NMS)
    candidates.sort((a, b) => b.score - a.score);
    const selected = [];
    while (candidates.length > 0) {
        const current = candidates.shift();
        selected.push(current);
        for (let i = candidates.length - 1; i >= 0; i--) {
            if (computeIoU(current.box, candidates[i].box) > IOU_THRESHOLD) {
                candidates.splice(i, 1);
            }
        }
    }
    return selected;
}

function drawDetections(enriched) {
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    const scaleX = overlay.width / INPUT_SIZE;
    const scaleY = overlay.height / INPUT_SIZE;

    enriched.forEach((det) => {
        const [x1, y1, x2, y2] = det.box;
        const color = det.proximity === "close" ? "#ff3b30" : det.proximity === "medium" ? "#ffcc00" : "#34c759";

        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(x1 * scaleX, y1 * scaleY, (x2 - x1) * scaleX, (y2 - y1) * scaleY);

        ctx.fillStyle = color;
        ctx.font = "bold 16px sans-serif";
        ctx.fillText(`${det.label} (${det.proximity})`, x1 * scaleX, Math.max(20, y1 * scaleY - 6));
    });
}

async function detectionLoop() {
    if (!isNavigating || !session) return;

    const t0 = performance.now();
    const inputTensor = preprocessFrame();
    const t1 = performance.now();

    const results = await session.run({ images: inputTensor });
    const outputTensor = Object.values(results)[0];
    const t2 = performance.now();

    const rawDetections = postprocess(outputTensor);
    const enriched = window.spatialEngine.evaluateDetections(rawDetections, INPUT_SIZE);
    drawDetections(enriched);

    const alert = window.spatialEngine.getAlertMessage(enriched);
    if (alert) {
        window.audioManager.vibrateAlert(alert.proximity);
        window.audioManager.speak(alert.text, alert.proximity === "close");
    }

    const t3 = performance.now();
    metricsBanner.textContent =
        `Prep: ${(t1 - t0).toFixed(1)}ms | Infer: ${(t2 - t1).toFixed(1)}ms | Total: ${(t3 - t0).toFixed(1)}ms`;

    const elapsed = t3 - t0;
    const nextDelay = Math.max(20, TARGET_INTERVAL_MS - elapsed);
    setTimeout(detectionLoop, nextDelay);
}

// No-Look Touch Gesture Surface (Single Tap = OCR placeholder, Double Tap = Pause/Resume)
document.getElementById("touch-surface").addEventListener("click", () => {
    const now = Date.now();
    if (now - lastTapTime < 320) {
        clearTimeout(tapTimeout);
        isNavigating = !isNavigating;
        if (isNavigating) {
            statusBanner.textContent = "NAVIGATION ACTIVE (Double-tap to pause)";
            window.audioManager.speak("Navigation resumed", true);
            detectionLoop();
        } else {
            statusBanner.textContent = "NAVIGATION PAUSED (Double-tap to resume)";
            window.audioManager.speak("Navigation paused", true);
        }
    } else {
        tapTimeout = setTimeout(() => {
            // Phase 3 will connect Capacitor ML Kit OCR here
            statusBanner.textContent = "TAP-TO-READ TRIGGERED (Ready for Phase 3 OCR)";
            window.audioManager.speak("Reading mode ready. Connect Android OCR in Phase 3.", true);
        }, 330);
    }
    lastTapTime = now;
});

window.addEventListener("DOMContentLoaded", initSystem);