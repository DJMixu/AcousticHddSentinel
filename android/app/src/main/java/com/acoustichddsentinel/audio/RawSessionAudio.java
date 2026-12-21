package com.acoustichddsentinel.audio;

import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

/**
 * Surowe audio całej sesji (TODO 2026-12-21: holdout z telefonu): próbki 22050 Hz po decymacji i odrzuceniu
 * rozbiegu HAL, PRZED sourcePreGain, auto-gain i boostem; plus metadane do pliku JSON obok WAV.
 *
 * Etykieta użytkownika, drive_id i mic_type są w JSON jako null: wypełnia je użytkownik / skrypt importu.
 * Werdykt modelu NIE jest etykietą (pole model_verdict).
 */
public final class RawSessionAudio {

    public static final String WAV_SUFFIX = ".session_raw.wav";
    public static final String JSON_SUFFIX = ".session_raw.json";

    private final float[] samples;
    private final int sampleRate;
    private final int hardwareSampleRate;
    private final String audioSource;
    private final float sourcePreGain;

    public RawSessionAudio(float[] samples, int sampleRate, int hardwareSampleRate, String audioSource, float sourcePreGain) {
        this.samples = samples;
        this.sampleRate = sampleRate;
        this.hardwareSampleRate = hardwareSampleRate;
        this.audioSource = audioSource;
        this.sourcePreGain = sourcePreGain;
    }

    public float[] getSamples() {
        return samples;
    }

    public int getSampleRate() {
        return sampleRate;
    }

    public int getHardwareSampleRate() {
        return hardwareSampleRate;
    }

    public String getAudioSource() {
        return audioSource;
    }

    public float getSourcePreGain() {
        return sourcePreGain;
    }

    public float getDurationSec() {
        return sampleRate > 0 && samples != null ? (float) samples.length / sampleRate : 0.0f;
    }

    /** Ścieżka pliku pobocznego dla reprezentatywnego WAV (np. rec_X.wav -> rec_X.session_raw.wav). */
    public static String siblingPath(String representativeWavPath, String suffix) {
        if (representativeWavPath == null) {
            return null;
        }
        String stem = representativeWavPath.toLowerCase(Locale.US).endsWith(".wav")
                ? representativeWavPath.substring(0, representativeWavPath.length() - 4)
                : representativeWavPath;
        return stem + suffix;
    }

    /** Metadane JSON (bez zależności od org.json, aby dało się testować w czystej Javie). */
    public String toMetadataJson(String modelVerdict, boolean modelFault, String modelName, String device,
                                 int lostAudioMs, float inputClippedFraction, long timestampMs) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("format_version", 1);
        m.put("timestamp_ms", timestampMs);
        m.put("sample_rate", sampleRate);
        m.put("hardware_sample_rate", hardwareSampleRate);
        m.put("duration_sec", getDurationSec());
        m.put("audio_source", audioSource);
        m.put("source_pre_gain_not_applied", sourcePreGain);
        m.put("device", device);
        m.put("model_name", modelName);
        m.put("model_verdict", modelVerdict);
        m.put("model_fault", modelFault);
        m.put("lost_audio_ms", lostAudioMs);
        m.put("input_clipped_fraction", inputClippedFraction);
        m.put("user_label", null);
        m.put("drive_id", null);
        m.put("mic_type", null);
        StringBuilder sb = new StringBuilder("{\n");
        int i = 0;
        for (Map.Entry<String, Object> e : m.entrySet()) {
            sb.append("  ").append(quote(e.getKey())).append(": ").append(value(e.getValue()));
            sb.append(++i < m.size() ? ",\n" : "\n");
        }
        return sb.append("}\n").toString();
    }

    private static String value(Object v) {
        if (v == null) {
            return "null";
        }
        if (v instanceof Boolean || v instanceof Integer || v instanceof Long) {
            return v.toString();
        }
        if (v instanceof Float) {
            float f = (Float) v;
            return Float.isFinite(f) ? String.format(Locale.US, "%.6g", f) : "null";
        }
        return quote(v.toString());
    }

    static String quote(String s) {
        StringBuilder sb = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format(Locale.US, "\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        return sb.append('"').toString();
    }
}
