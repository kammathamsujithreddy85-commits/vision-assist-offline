// src/app.js
import "./audioManager.js";
import "./spatialEngine.js";
import { Capacitor } from "@capacitor/core";
import { Filesystem, Directory } from "@capacitor/filesystem";
import { Script, TextRecognition } from "@capacitor-mlkit/text-recognition";

const MODEL_PATH = "./models/yolov8n_320.onnx";
const INPUT_SIZE = 320;
const CONF_THRESHOLD = 0.45;
const IOU_THRESHOLD = 0.45;
const TARGET_INTERVAL_MS = 280;

let session = null;
let activeBackend = "WASM";
let isNavigating = false;
let isReadingText = false;
let lastTapTime = 0;
let tapTimeout = null;

const video = document.getElementById("camera");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const statusBanner = document.getElementById("status-banner");
const metricsBanner = document.getElementById("metrics-banner");

const prepCanvas = document.createElement("canvas");
prepCanvas.width = INPUT_SIZE;
prepCanvas.height = INPUT_SIZE;
const prepCtx = prepCanvas.getContext("2d", { willReadFrequently: true });

const AREA = INPUT_SIZE * INPUT_SIZE;
const AREA2 = AREA * 2;
const NORM_LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) {
    NORM_LUT[i] = i / 255;
}
const float32Buffer = new Float32Array(3 * AREA);
const reusableInputTensor = new ort.Tensor("float32", float32Buffer, [1, 3, INPUT_SIZE, INPUT_SIZE]);

async function createBestSession() {
    ort.env.wasm.wasmPaths = `${window.location.origin}/vendor/`;
    ort.env.wasm.simd = true;
    ort.env.wasm.numThreads = 1;

    if (typeof navigator !== "undefined" && "gpu" in navigator) {
        try {
            const adapter = await navigator.gpu.requestAdapter();
            if (adapter) {
                const gpuSession = await ort.InferenceSession.create(MODEL_PATH, {
                    executionProviders: ["webgpu"],
                    graphOptimizationLevel: "all"
                });
                activeBackend = "WebGPU";
                return gpuSession;
            }
        } catch (gpuErr) {
            console.warn("WebGPU unavailable, falling back to WASM:", gpuErr);
        }
    }

    activeBackend = "WASM";
    return ort.InferenceSession.create(MODEL_PATH, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all"
    });
}

async function initSystem() {
    try {
        statusBanner.textContent = "Loading offline AI model...";
        session = await createBestSession();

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
        statusBanner.textContent = "NAVIGATION ACTIVE (Tap: Read Text | Double-Tap: Pause)";
        window.audioManager.speak("Navigation active. Tap screen to read text.", true, true);
        detectionLoop();
    } catch (err) {
        console.error(err);
        statusBanner.textContent = `Init Error: ${err.message}`;
    }
}

function preprocessFrame() {
    prepCtx.drawImage(video, 0, 0, INPUT_SIZE, INPUT_SIZE);
    const data = prepCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
    const buf = float32Buffer;
    const lut = NORM_LUT;
    const a1 = AREA;
    const a2 = AREA2;

    for (let i = 0, offset = 0; i < a1; i++, offset += 4) {
        buf[i] = lut[data[offset]];
        buf[a1 + i] = lut[data[offset + 1]];
        buf[a2 + i] = lut[data[offset + 2]];
    }
    return reusableInputTensor;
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
    const data = outputTensor.data;
    const numAnchors = 2100;
    const numClasses = 80;
    const candidates = [];
    const classBase = 4 * numAnchors;

    for (let i = 0; i < numAnchors; i++) {
        let maxScore = 0;
        let classId = -1;

        for (let c = 0, idx = classBase + i; c < numClasses; c++, idx += numAnchors) {
            const score = data[idx];
            if (score > maxScore) {
                maxScore = score;
                classId = c;
            }
        }

        if (maxScore >= CONF_THRESHOLD) {
            const cx = data[i];
            const cy = data[numAnchors + i];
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
    if (!enriched.length) return;

    const scaleX = overlay.width / INPUT_SIZE;
    const scaleY = overlay.height / INPUT_SIZE;
    ctx.lineWidth = 3;
    ctx.font = "bold 16px sans-serif";

    for (let i = 0; i < enriched.length; i++) {
        const det = enriched[i];
        const [x1, y1, x2, y2] = det.box;
        const color = det.proximity === "close" ? "#ff3b30" : det.proximity === "medium" ? "#ffcc00" : "#34c759";

        ctx.strokeStyle = color;
        ctx.strokeRect(x1 * scaleX, y1 * scaleY, (x2 - x1) * scaleX, (y2 - y1) * scaleY);

        ctx.fillStyle = color;
        ctx.fillText(`${det.label} (${det.proximity})`, x1 * scaleX, Math.max(20, y1 * scaleY - 6));
    }
}

async function detectionLoop() {
    if (!isNavigating || isReadingText || !session) return;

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
        window.audioManager.speak(alert.text, alert.proximity === "close", false);
    }

    const t3 = performance.now();
    metricsBanner.textContent =
        `${activeBackend} | Prep: ${(t1 - t0).toFixed(1)}ms | Infer: ${(t2 - t1).toFixed(1)}ms | Total: ${(t3 - t0).toFixed(1)}ms`;

    const elapsed = t3 - t0;
    const nextDelay = Math.max(16, TARGET_INTERVAL_MS - elapsed);
    setTimeout(detectionLoop, nextDelay);
}

// On-Demand Offline OCR (Pipeline B)
async function captureAndReadText() {
    if (isReadingText) return;
    isReadingText = true;
    const ocrStart = performance.now();

    statusBanner.textContent = "READING TEXT OFFLINE...";
    window.audioManager.speak("Scanning text", true, true);

    try {
        if (!Capacitor.isNativePlatform()) {
            statusBanner.textContent = "OCR requires Android APK (Web demo active)";
            window.audioManager.speak("Offline text reading runs on the Android app.", true, true);
            return;
        }

        const snapCanvas = document.createElement("canvas");
        snapCanvas.width = video.videoWidth || 640;
        snapCanvas.height = video.videoHeight || 480;
        snapCanvas.getContext("2d").drawImage(video, 0, 0);

        const base64Data = snapCanvas.toDataURL("image/jpeg", 0.9).split(",")[1];
        const savedFile = await Filesystem.writeFile({
            path: "ocr_capture.jpg",
            data: base64Data,
            directory: Directory.Cache
        });

        const { text } = await TextRecognition.processImage({
            path: savedFile.uri,
            script: Script.Latin
        });

        const ocrDuration = (performance.now() - ocrStart).toFixed(0);
        const cleanedText = (text || "").replace(/\s+/g, " ").trim();

        if (cleanedText.length > 0) {
            statusBanner.textContent = `READ (${ocrDuration}ms): ${cleanedText.slice(0, 60)}...`;
            window.audioManager.speak(cleanedText, true, true);
        } else {
            statusBanner.textContent = "No readable text found";
            window.audioManager.speak("No readable text found. Hold steady and tap again.", true, true);
        }
    } catch (err) {
        console.error(err);
        statusBanner.textContent = `OCR Error: ${err.message}`;
        window.audioManager.speak("Could not read text.", true, true);
    } finally {
        isReadingText = false;
        if (isNavigating) {
            setTimeout(() => {
                statusBanner.textContent = "NAVIGATION ACTIVE (Tap: Read Text | Double-Tap: Pause)";
                detectionLoop();
            }, 1500);
        }
    }
}

document.getElementById("touch-surface").addEventListener("click", () => {
    const now = Date.now();
    if (now - lastTapTime < 320) {
        clearTimeout(tapTimeout);
        isNavigating = !isNavigating;
        if (isNavigating) {
            statusBanner.textContent = "NAVIGATION ACTIVE (Tap: Read Text | Double-Tap: Pause)";
            window.audioManager.speak("Navigation resumed", true, true);
            detectionLoop();
        } else {
            statusBanner.textContent = "NAVIGATION PAUSED (Double-Tap to resume)";
            window.audioManager.speak("Navigation paused", true, true);
        }
    } else {
        tapTimeout = setTimeout(() => {
            captureAndReadText();
        }, 330);
    }
    lastTapTime = now;
});

window.addEventListener("DOMContentLoaded", initSystem);
