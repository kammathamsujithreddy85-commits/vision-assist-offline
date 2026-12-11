// src/audioManager.js
import { Haptics, ImpactStyle } from "@capacitor/haptics";

class AudioManager {
    constructor() {
        this.synth = window.speechSynthesis;
        this.isMuted = false;
        this.lastVibrateAt = 0;
    }

    speak(text, priority = false, immediate = false) {
        if (this.isMuted || !text) return;

        if (window.NativeAssist) {
            if (immediate && typeof window.NativeAssist.speakImmediate === "function") {
                window.NativeAssist.speakImmediate(String(text));
                return;
            }
            if (typeof window.NativeAssist.speak === "function") {
                window.NativeAssist.speak(String(text), Boolean(priority));
                return;
            }
        }

        if (!this.synth) return;

        if (priority || immediate) {
            this.synth.cancel();
        } else if (this.synth.speaking) {
            return;
        }

        const utterance = new SpeechSynthesisUtterance(text);
        utterance.rate = 1.05;
        utterance.pitch = 1.0;
        this.synth.speak(utterance);
    }

    async vibrateAlert(proximity) {
        if (this.isMuted) return;

        const now = Date.now();
        const cooldown = proximity === "close" ? 800 : 1400;
        if (now - this.lastVibrateAt < cooldown) {
            return;
        }
        this.lastVibrateAt = now;

        if (window.NativeAssist) {
            if (proximity === "close" && typeof window.NativeAssist.playTone === "function") {
                window.NativeAssist.playTone(true);
            }
            if (typeof window.NativeAssist.vibrate === "function") {
                if (proximity === "close") {
                    window.NativeAssist.vibrate(350, true);
                } else if (proximity === "medium") {
                    window.NativeAssist.vibrate(100, false);
                }
                return;
            }
        }

        try {
            if (proximity === "close") {
                await Haptics.vibrate({ duration: 350 });
            } else if (proximity === "medium") {
                await Haptics.impact({ style: ImpactStyle.Medium });
            }
        } catch {
            if ("vibrate" in navigator) {
                navigator.vibrate(proximity === "close" ? [180, 80, 180] : 90);
            }
        }
    }
}

window.audioManager = new AudioManager();
