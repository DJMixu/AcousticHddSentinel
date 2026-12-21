package com.acoustichddsentinel.audio;

/**
 * Szacunek ramek utraconych przez przepełnienie bufora AudioRecord (TODO 2026-12-21).
 *
 * framePosition z AudioRecord.getTimestamp() liczy ramki przechwycone przez HAL, także te nadpisane
 * w pełnym buforze; framesRead liczy ramki faktycznie odczytane. Zaległość (framePosition - framesRead)
 * tuż po odczycie jest mała i stała; utracone ramki trwale ją podnoszą. Szacunek = wzrost zaległości
 * ponad najmniejszą obserwowaną, minus tolerancja na jitter HAL. Niezweryfikowane na telefonie.
 */
public final class AudioGapEstimator {

    private final long toleranceFrames;
    private long minBacklog = Long.MAX_VALUE;
    private long maxLostFrames = 0L;
    private int updates = 0;

    public AudioGapEstimator(long toleranceFrames) {
        this.toleranceFrames = Math.max(0L, toleranceFrames);
    }

    /** Wywoływać tuż po odczycie, gdy getTimestamp() się powiódł. */
    public void update(long framePosition, long framesRead) {
        long backlog = framePosition - framesRead;
        updates++;
        if (backlog < minBacklog) {
            minBacklog = backlog;
        }
        long lost = backlog - minBacklog - toleranceFrames;
        if (lost > maxLostFrames) {
            maxLostFrames = lost;
        }
    }

    public long getLostFrames() {
        return maxLostFrames;
    }

    public int getUpdates() {
        return updates;
    }

    public int getLostMs(int sampleRate) {
        if (sampleRate <= 0) {
            return 0;
        }
        return (int) Math.min(Integer.MAX_VALUE, maxLostFrames * 1000L / sampleRate);
    }
}
