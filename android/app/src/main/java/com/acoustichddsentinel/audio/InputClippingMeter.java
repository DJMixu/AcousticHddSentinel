package com.acoustichddsentinel.audio;

/**
 * Przesterowanie wejścia liczone na surowych próbkach PCM 16-bit przed filtrem i decymacją (TODO 2026-12-21).
 *
 * Po filtrze dolnoprzepustowym i decymacji wierzchołki są zaokrąglone, więc detektor strażnika
 * (flatness, płaskie serie) nie widzi przesterowania. Tu liczymy próbki |s| >= {@link #CLIP_LEVEL}.
 * Wynik służy wyłącznie jako ostrzeżenie jakości pomiaru, nie jako weto.
 */
public final class InputClippingMeter {

    /** Próg próbki uznanej za przesterowaną (pełna skala 16-bit = 32767). */
    public static final int CLIP_LEVEL = 32700;
    /** Minimalny udział przesterowanych próbek, od którego ostrzegamy (0.1%). */
    public static final float WARNING_FRACTION = 0.001f;

    private long clipped = 0L;
    private long total = 0L;

    public void accumulate(short[] buffer, int count) {
        int n = Math.min(count, buffer.length);
        for (int i = 0; i < n; i++) {
            int s = buffer[i];
            if (s >= CLIP_LEVEL || s <= -CLIP_LEVEL) {
                clipped++;
            }
        }
        if (n > 0) {
            total += n;
        }
    }

    public long getClippedSamples() {
        return clipped;
    }

    public long getTotalSamples() {
        return total;
    }

    public float getClippedFraction() {
        return total > 0 ? (float) clipped / total : 0.0f;
    }

    public boolean isWarning() {
        return total > 0 && getClippedFraction() >= WARNING_FRACTION;
    }
}
