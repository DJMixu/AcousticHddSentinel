package com.acoustichddsentinel.audio;

/**
 * Kontener pojedynczego wycinka audio zarejestrowanego przez mikrofon sprzętowy.
 */
public final class AudioChunk {

    private final int windowIndex;
    private final float[] samples;
    private final int sampleRate;
    private final float rms;
    private final float rawRms;
    private final float[] rawSamples;
    private final long timestamp;

    public AudioChunk(int windowIndex, float[] samples, int sampleRate, float rms, long timestamp) {
        this(windowIndex, samples, sampleRate, rms, rms, null, timestamp);
    }

    public AudioChunk(int windowIndex, float[] samples, int sampleRate, float rms, float rawRms, long timestamp) {
        this(windowIndex, samples, sampleRate, rms, rawRms, null, timestamp);
    }

    public AudioChunk(
            int windowIndex,
            float[] samples,
            int sampleRate,
            float rms,
            float rawRms,
            float[] rawSamples,
            long timestamp
    ) {
        this.windowIndex = windowIndex;
        this.samples = samples;
        this.sampleRate = sampleRate;
        this.rms = rms;
        this.rawRms = rawRms;
        this.rawSamples = rawSamples;
        this.timestamp = timestamp;
    }

    public int getWindowIndex() {
        return windowIndex;
    }

    public float[] getSamples() {
        return samples;
    }

    public int getSampleRate() {
        return sampleRate;
    }

    public float getRms() {
        return rms;
    }

    /**
     * Zwraca RMS policzone po usunięciu DC offsetu i przed zastosowaniem sourcePreGain/Auto-Gain boosta (H3).
     */
    public float getRawRms() {
        return rawRms;
    }

    /**
     * Zwraca surowe próbki (po usunięciu DC offsetu, przed sourcePreGain/Auto-Gain boostem) lub null w trybie zgodności.
     */
    public float[] getRawSamples() {
        return rawSamples;
    }

    public long getTimestamp() {
        return timestamp;
    }

    public float getDurationSeconds() {
        return (float) samples.length / sampleRate;
    }
}
