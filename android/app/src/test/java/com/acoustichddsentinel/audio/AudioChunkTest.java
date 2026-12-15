package com.acoustichddsentinel.audio;

import org.junit.Test;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

/**
 * Testy jednostkowe obiektu kontenera AudioChunk.
 */
public class AudioChunkTest {

    @Test
    public void testAudioChunkProperties() {
        float[] samples = new float[66150]; // 3.0s przy 22050 Hz
        long now = System.currentTimeMillis();

        AudioChunk chunk = new AudioChunk(1, samples, 22050, 0.045f, now);

        assertEquals(1, chunk.getWindowIndex());
        assertNotNull(chunk.getSamples());
        assertEquals(66150, chunk.getSamples().length);
        assertEquals(22050, chunk.getSampleRate());
        assertEquals(0.045f, chunk.getRms(), 1e-5f);
        assertEquals(0.045f, chunk.getRawRms(), 1e-5f);
        assertEquals(now, chunk.getTimestamp());
        assertEquals(3.0f, chunk.getDurationSeconds(), 1e-4f);
    }

    @Test
    public void testPrepareAudioChunkRawRmsBeforeGainAndPreGainSaturationGuard() {
        int n = 66150;
        // 1. Ciche okno [0.0003, 0.002) z DC offsetem 0.05: rawRms musi zostać policzone PO usunięciu DC i PRZED boostem
        float[] quietWithDc = new float[n];
        for (int i = 0; i < n; i++) {
            quietWithDc[i] = 0.05f + 0.0014f * (float) Math.sin(2.0 * Math.PI * 120.0 * i / 22050.0);
        }
        AudioChunk quietChunk = AudioRecorder.prepareAudioChunk(0, quietWithDc, 22050, 1.0f, 1234L);
        assertTrue("rawRms musi być < 0.002 po usunięciu DC offsetu", quietChunk.getRawRms() < 0.002f);
        assertTrue("rawRms musi być >= 0.0003", quietChunk.getRawRms() >= 0.0003f);
        assertEquals("Boostowane okno powinno osiągnąć TARGET_BOOST_RMS=0.025", 0.025f, quietChunk.getRms(), 0.002f);
        assertNotNull(quietChunk.getRawSamples());

        // 2. Głośniejszy sygnał z sourcePreGain = 8.0f nie może zostać sztucznie przesterowany > 1.0f
        float[] loudRaw = new float[n];
        for (int i = 0; i < n; i++) {
            loudRaw[i] = 0.25f * (float) Math.sin(2.0 * Math.PI * 120.0 * i / 22050.0);
        }
        AudioChunk loudChunk = AudioRecorder.prepareAudioChunk(1, loudRaw, 22050, 8.0f, 5678L);
        float maxAbs = 0f;
        for (float s : loudChunk.getSamples()) {
            maxAbs = Math.max(maxAbs, Math.abs(s));
        }
        assertTrue("sourcePreGain=8.0 nie może spowodować przekroczenia 1.0f (zmierzono: " + maxAbs + ")", maxAbs <= 1.0f);
        assertTrue("rawRms musi pozostać przed sourcePreGain (~0.177)", loudChunk.getRawRms() < 0.20f);
    }
}
