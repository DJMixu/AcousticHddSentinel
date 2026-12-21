package com.acoustichddsentinel.audio;

import org.junit.Test;

import static org.junit.Assert.assertEquals;

public class AudioGapEstimatorTest {

    @Test
    public void steadyBacklogWithinToleranceIsNoGap() {
        AudioGapEstimator e = new AudioGapEstimator(4410);
        long read = 0;
        for (int i = 0; i < 50; i++) {
            read += 2048;
            e.update(read + 1024 + (i % 3) * 500, read);
        }
        assertEquals(0L, e.getLostFrames());
        assertEquals(0, e.getLostMs(44100));
    }

    @Test
    public void overrunRaisesBacklogPermanently() {
        AudioGapEstimator e = new AudioGapEstimator(4410);
        long read = 0;
        long captured = 0;
        for (int i = 0; i < 10; i++) {
            read += 2048;
            captured += 2048;
            e.update(captured + 1000, read);
        }
        captured += 44100; // 1 s nadpisane w pełnym buforze, nigdy nieodczytane
        for (int i = 0; i < 10; i++) {
            read += 2048;
            captured += 2048;
            e.update(captured + 1000, read);
        }
        assertEquals(44100L - 4410L, e.getLostFrames());
        assertEquals(900, e.getLostMs(44100));
    }

    @Test
    public void invalidSampleRateGivesZero() {
        AudioGapEstimator e = new AudioGapEstimator(0);
        e.update(0, 0);
        e.update(1000, 0);
        assertEquals(0, e.getLostMs(0));
    }
}
