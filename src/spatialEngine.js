// src/spatialEngine.js
// Converts YOLOv8 detections into spatial cues with duplicate suppression

const COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
];

class SpatialEngine {
    constructor(cooldownMs = 4000) {
        this.cooldownMs = cooldownMs;
        this.lastAnnounced = new Map(); // Tracks "label-zone-proximity" -> timestamp
        this.lastAnyAlertAt = 0;
    }

    evaluateDetections(detections, imgSize = 320) {
        if (!detections || detections.length === 0) return [];

        const enriched = detections.map((det) => {
            const [x1, y1, x2, y2] = det.box;
            const boxHeight = Math.max(0, y2 - y1);
            const centerX = (x1 + x2) / 2;

            // 1. Horizontal Zone (Left / Center / Right)
            const normX = centerX / imgSize;
            let zone = "ahead";
            if (normX < 0.35) zone = "on your left";
            else if (normX > 0.65) zone = "on your right";

            // 2. Visual Proximity Heuristic (Normalized Box Height)
            const normHeight = boxHeight / imgSize;
            let proximity = "far";
            let priorityScore = 1;

            if (normHeight >= 0.52) {
                proximity = "close";
                priorityScore = 3;
            } else if (normHeight >= 0.26) {
                proximity = "medium";
                priorityScore = 2;
            }

            return {
                ...det,
                zone,
                proximity,
                priorityScore
            };
        });

        // Sort by highest urgency (closest & centered obstacles first)
        enriched.sort((a, b) => {
            const aCenterBonus = a.zone === "ahead" ? 1 : 0;
            const bCenterBonus = b.zone === "ahead" ? 1 : 0;
            return (b.priorityScore + bCenterBonus) - (a.priorityScore + aCenterBonus);
        });

        return enriched;
    }

    getAlertMessage(enrichedDetections) {
        if (!enrichedDetections.length) return null;

        const top = enrichedDetections[0];
        if (top.proximity === "far") return null; // Ignore distant clutter

        const now = Date.now();
        const minGlobalGap = top.proximity === "close" ? 900 : 1600;
        if (now - this.lastAnyAlertAt < minGlobalGap) {
            return null;
        }

        const key = `${top.label}-${top.zone}-${top.proximity}`;
        const lastTime = this.lastAnnounced.get(key) || 0;

        if (now - lastTime < this.cooldownMs) {
            return null; // Suppress repeated warning
        }

        this.lastAnnounced.set(key, now);
        this.lastAnyAlertAt = now;
        return {
            text: `${top.label} ${top.zone}, ${top.proximity}`,
            proximity: top.proximity
        };
    }
}

window.COCO_CLASSES = COCO_CLASSES;
window.spatialEngine = new SpatialEngine(4000);
