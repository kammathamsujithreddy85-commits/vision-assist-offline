package com.vbit.visionassist;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.media.AudioAttributes;
import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioTrack;
import android.os.Build;
import android.os.Bundle;
import android.os.SystemClock;
import android.os.VibrationAttributes;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.os.VibratorManager;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.speech.tts.Voice;
import android.util.Log;
import android.view.HapticFeedbackConstants;
import android.webkit.JavascriptInterface;
import androidx.activity.EdgeToEdge;
import com.getcapacitor.BridgeActivity;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends BridgeActivity implements TextToSpeech.OnInitListener {
    private static final String TAG = "VisionAssistNative";
    private static final int SAMPLE_RATE = 22050;
    private static final long OBSTACLE_FLUSH_MIN_AGE_MS = 1100L;

    private TextToSpeech tts;
    private volatile boolean ttsReady = false;
    private volatile boolean utteranceActive = false;
    private volatile long lastUtteranceStartMs = 0L;
    private volatile boolean ttsRetriedFallbackVoice = false;
    private String pendingSpeech = null;
    private boolean pendingPriority = false;
    private String lastSpokenText = null;

    private Vibrator vibrator;
    private final ExecutorService toneExecutor = Executors.newSingleThreadExecutor();
    private short[] urgentTonePcm;
    private short[] mediumTonePcm;
    private long lastToneMs = 0L;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);

        initVibrator();
        initToneBuffers();
        initTts();

        if (this.bridge != null && this.bridge.getWebView() != null) {
            this.bridge.getWebView().addJavascriptInterface(new NativeAssistBridge(), "NativeAssist");
        }
    }

    private void initVibrator() {
        Context appCtx = getApplicationContext();
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            VibratorManager vm = (VibratorManager) appCtx.getSystemService(Context.VIBRATOR_MANAGER_SERVICE);
            if (vm != null) {
                vibrator = vm.getDefaultVibrator();
            }
        }
        if (vibrator == null) {
            vibrator = (Vibrator) appCtx.getSystemService(Context.VIBRATOR_SERVICE);
        }
        int perm = checkSelfPermission(Manifest.permission.VIBRATE);
        boolean hasVib = vibrator != null && vibrator.hasVibrator();
        boolean hasAmp = vibrator != null && vibrator.hasAmplitudeControl();
        Log.i(TAG, "Vibrator init: permGranted=" + (perm == PackageManager.PERMISSION_GRANTED)
            + ", hasVibrator=" + hasVib + ", hasAmplitudeControl=" + hasAmp);
    }

    private void initTts() {
        tts = new TextToSpeech(getApplicationContext(), this);
        tts.setOnUtteranceProgressListener(new UtteranceProgressListener() {
            @Override
            public void onStart(String utteranceId) {
                utteranceActive = true;
                lastUtteranceStartMs = SystemClock.elapsedRealtime();
                Log.d(TAG, "TTS onStart: " + utteranceId);
            }

            @Override
            public void onDone(String utteranceId) {
                utteranceActive = false;
                Log.d(TAG, "TTS onDone: " + utteranceId);
            }

            @Override
            public void onStop(String utteranceId, boolean interrupted) {
                utteranceActive = false;
                Log.d(TAG, "TTS onStop: " + utteranceId + ", interrupted=" + interrupted);
            }

            @Override
            @Deprecated
            public void onError(String utteranceId) {
                onError(utteranceId, TextToSpeech.ERROR);
            }

            @Override
            public void onError(String utteranceId, int errorCode) {
                utteranceActive = false;
                Log.e(TAG, "TTS onError: " + utteranceId + ", errorCode=" + errorCode);
                if (!ttsRetriedFallbackVoice && ttsReady && tts != null) {
                    ttsRetriedFallbackVoice = true;
                    runOnUiThread(() -> {
                        if (selectFallbackOfflineVoice() && lastSpokenText != null) {
                            speakInternal(lastSpokenText, true, true);
                        } else {
                            playToneAsync(true);
                        }
                    });
                }
            }
        });
    }

    @Override
    public void onInit(int status) {
        if (status == TextToSpeech.SUCCESS) {
            AudioAttributes attrs = new AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build();
            tts.setAudioAttributes(attrs);

            boolean voiceChosen = selectBestOfflineEnglishVoice();
            if (!voiceChosen) {
                int langResult = tts.setLanguage(Locale.getDefault());
                if (langResult == TextToSpeech.LANG_MISSING_DATA || langResult == TextToSpeech.LANG_NOT_SUPPORTED) {
                    tts.setLanguage(Locale.US);
                }
            }

            tts.setSpeechRate(1.05f);
            tts.setPitch(1.0f);
            ttsReady = true;

            AudioManager am = (AudioManager) getSystemService(Context.AUDIO_SERVICE);
            int musicVol = am != null ? am.getStreamVolume(AudioManager.STREAM_MUSIC) : -1;
            int musicMax = am != null ? am.getStreamMaxVolume(AudioManager.STREAM_MUSIC) : -1;
            Log.i(TAG, "TTS initialized: engine=" + tts.getDefaultEngine()
                + ", voice=" + (tts.getVoice() != null ? tts.getVoice().getName() : "default")
                + ", mediaVol=" + musicVol + "/" + musicMax);

            String queued;
            boolean queuedPriority;
            synchronized (this) {
                queued = pendingSpeech;
                queuedPriority = pendingPriority;
                pendingSpeech = null;
            }
            if (queued != null) {
                speakInternal(queued, queuedPriority, true);
            }
        } else {
            Log.e(TAG, "TextToSpeech init failed with status: " + status);
        }
    }

    private boolean selectBestOfflineEnglishVoice() {
        try {
            Set<Voice> voices = tts.getVoices();
            if (voices == null || voices.isEmpty()) return false;

            Locale sysLocale = Locale.getDefault();
            Voice bestSysLocale = null;
            Voice bestEnIn = null;
            Voice bestEnUs = null;
            Voice bestAnyEn = null;

            for (Voice v : voices) {
                if (v == null || v.getLocale() == null) continue;
                if (v.isNetworkConnectionRequired()) continue;
                Set<String> features = v.getFeatures();
                if (features != null && features.contains(TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED)) {
                    continue;
                }
                Locale loc = v.getLocale();
                if (!"en".equalsIgnoreCase(loc.getLanguage())) continue;

                if (loc.equals(sysLocale) && bestSysLocale == null) {
                    bestSysLocale = v;
                } else if ("IN".equalsIgnoreCase(loc.getCountry()) && bestEnIn == null) {
                    bestEnIn = v;
                } else if ("US".equalsIgnoreCase(loc.getCountry()) && bestEnUs == null) {
                    bestEnUs = v;
                } else if (bestAnyEn == null) {
                    bestAnyEn = v;
                }
            }

            Voice chosen = bestSysLocale != null ? bestSysLocale
                : (bestEnIn != null ? bestEnIn : (bestEnUs != null ? bestEnUs : bestAnyEn));
            if (chosen != null) {
                int res = tts.setVoice(chosen);
                Log.i(TAG, "Selected offline TTS voice: " + chosen.getName()
                    + " (" + chosen.getLocale() + "), result=" + res);
                return res == TextToSpeech.SUCCESS;
            }
        } catch (Exception e) {
            Log.w(TAG, "Failed to enumerate TTS voices", e);
        }
        return false;
    }

    private boolean selectFallbackOfflineVoice() {
        try {
            Voice current = tts.getVoice();
            Set<Voice> voices = tts.getVoices();
            if (voices == null) return false;
            for (Voice v : voices) {
                if (v == null || v.getLocale() == null) continue;
                if (v.isNetworkConnectionRequired()) continue;
                Set<String> features = v.getFeatures();
                if (features != null && features.contains(TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED)) {
                    continue;
                }
                if (current != null && v.getName().equals(current.getName())) continue;
                if ("en".equalsIgnoreCase(v.getLocale().getLanguage())) {
                    int res = tts.setVoice(v);
                    Log.i(TAG, "Switched to fallback TTS voice: " + v.getName() + ", res=" + res);
                    return res == TextToSpeech.SUCCESS;
                }
            }
        } catch (Exception e) {
            Log.w(TAG, "Fallback voice selection failed", e);
        }
        return false;
    }

    private void speakInternal(String text, boolean priority, boolean forceInterrupt) {
        if (text == null || text.isEmpty() || tts == null) return;
        if (!ttsReady) {
            synchronized (this) {
                pendingSpeech = text;
                pendingPriority = priority || forceInterrupt;
            }
            return;
        }

        long now = SystemClock.elapsedRealtime();
        boolean speakingNow = utteranceActive || tts.isSpeaking();

        if (!forceInterrupt) {
            if (!priority && speakingNow) {
                return;
            }
            if (priority && speakingNow && (now - lastUtteranceStartMs) < OBSTACLE_FLUSH_MIN_AGE_MS) {
                return;
            }
        }

        lastSpokenText = text;
        int queueMode = (priority || forceInterrupt) ? TextToSpeech.QUEUE_FLUSH : TextToSpeech.QUEUE_ADD;
        Bundle params = new Bundle();
        params.putFloat(TextToSpeech.Engine.KEY_PARAM_VOLUME, 1.0f);
        int res = tts.speak(text, queueMode, params, "va_" + now);
        if (res == TextToSpeech.ERROR) {
            Log.e(TAG, "tts.speak returned ERROR for: " + text);
            playToneAsync(priority);
        }
    }

    private void initToneBuffers() {
        // Urgent double beep: 880 Hz (55ms) + gap (45ms) + 1046 Hz (55ms)
        int part1 = (int) (SAMPLE_RATE * 0.055);
        int gap = (int) (SAMPLE_RATE * 0.045);
        int part2 = (int) (SAMPLE_RATE * 0.055);
        urgentTonePcm = new short[part1 + gap + part2];
        fillSineTone(urgentTonePcm, 0, part1, 880.0, 0.35);
        fillSineTone(urgentTonePcm, part1 + gap, part2, 1046.5, 0.40);

        // Medium single chime: 587 Hz (45ms)
        int medLen = (int) (SAMPLE_RATE * 0.045);
        mediumTonePcm = new short[medLen];
        fillSineTone(mediumTonePcm, 0, medLen, 587.33, 0.22);
    }

    private void fillSineTone(short[] buffer, int offset, int length, double freqHz, double amplitude) {
        int fadeSamples = Math.min(length / 4, (int) (SAMPLE_RATE * 0.008));
        for (int i = 0; i < length; i++) {
            double env = 1.0;
            if (i < fadeSamples) {
                env = (double) i / fadeSamples;
            } else if (i > length - fadeSamples) {
                env = (double) (length - i) / fadeSamples;
            }
            double sample = Math.sin(2.0 * Math.PI * freqHz * i / SAMPLE_RATE) * amplitude * env;
            buffer[offset + i] = (short) (sample * Short.MAX_VALUE);
        }
    }

    private void playToneAsync(boolean isUrgent) {
        long now = SystemClock.elapsedRealtime();
        if (now - lastToneMs < (isUrgent ? 750L : 1400L)) {
            return;
        }
        lastToneMs = now;
        final short[] pcm = isUrgent ? urgentTonePcm : mediumTonePcm;
        if (pcm == null) return;

        toneExecutor.execute(() -> {
            AudioTrack track = null;
            try {
                track = new AudioTrack.Builder()
                    .setAudioAttributes(
                        new AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                            .build()
                    )
                    .setAudioFormat(
                        new AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(SAMPLE_RATE)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                            .build()
                    )
                    .setTransferMode(AudioTrack.MODE_STATIC)
                    .setBufferSizeInBytes(pcm.length * 2)
                    .build();

                track.write(pcm, 0, pcm.length);
                track.play();
                Thread.sleep((pcm.length * 1000L) / SAMPLE_RATE + 30L);
            } catch (Exception e) {
                Log.w(TAG, "Alert tone playback failed", e);
            } finally {
                if (track != null) {
                    try {
                        track.stop();
                    } catch (Exception ignored) {
                    }
                    track.release();
                }
            }
        });
    }

    private void vibrateInternal(int durationMs, boolean isUrgent) {
        boolean vibrated = false;
        if (vibrator != null && vibrator.hasVibrator()) {
            try {
                VibrationEffect effect;
                if (isUrgent) {
                    effect = VibrationEffect.createWaveform(
                        new long[] { 0, 160, 70, 160 },
                        new int[] { 0, 255, 0, 255 },
                        -1
                    );
                } else {
                    int safeDuration = Math.max(40, durationMs);
                    effect = VibrationEffect.createOneShot(safeDuration, VibrationEffect.DEFAULT_AMPLITUDE);
                }

                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    VibrationAttributes attrs = new VibrationAttributes.Builder()
                        .setUsage(VibrationAttributes.USAGE_MEDIA)
                        .build();
                    vibrator.vibrate(effect, attrs);
                } else {
                    AudioAttributes audioAttrs = new AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                        .build();
                    vibrator.vibrate(effect, audioAttrs);
                }
                vibrated = true;
            } catch (Exception e) {
                Log.e(TAG, "Vibrator.vibrate failed", e);
            }
        }

        if (!vibrated) {
            runOnUiThread(() -> {
                if (bridge != null && bridge.getWebView() != null) {
                    bridge.getWebView().performHapticFeedback(
                        HapticFeedbackConstants.LONG_PRESS,
                        HapticFeedbackConstants.FLAG_IGNORE_VIEW_SETTING
                    );
                }
            });
        }
    }

    @Override
    public void onDestroy() {
        toneExecutor.shutdownNow();
        if (tts != null) {
            tts.stop();
            tts.shutdown();
        }
        super.onDestroy();
    }

    public class NativeAssistBridge {
        @JavascriptInterface
        public void speak(String text, boolean priority) {
            runOnUiThread(() -> speakInternal(text, priority, false));
        }

        @JavascriptInterface
        public void speakImmediate(String text) {
            runOnUiThread(() -> speakInternal(text, true, true));
        }

        @JavascriptInterface
        public void playTone(boolean isUrgent) {
            playToneAsync(isUrgent);
        }

        @JavascriptInterface
        public void stopSpeaking() {
            runOnUiThread(() -> {
                if (tts != null && ttsReady) {
                    tts.stop();
                    utteranceActive = false;
                }
            });
        }

        @JavascriptInterface
        public void vibrate(int durationMs, boolean isUrgent) {
            runOnUiThread(() -> vibrateInternal(durationMs, isUrgent));
        }
    }
}
