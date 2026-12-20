package com.acoustichddsentinel.dsp;

import org.junit.Before;
import org.junit.Test;

import static org.junit.Assert.*;

/**
 * Test jednostkowy dla RpmHarmonicsAnalyzer w czystej Javie.
 * Weryfikuje:
 * 1. Detekcję 5400 RPM (90 Hz fundamentalna + harmoniczne)
 * 2. Detekcję 7200 RPM (120 Hz fundamentalna + harmoniczne)
 * 3. Odrzucanie szumu wentylatora PC (140 Hz BPF + szum)
 * 4. Wykrywanie zatarcia silnika (Stall Beep 1500 Hz)
 * 5. Zachowanie przy ciszy (RMS < 0.002)
 */
public class RpmHarmonicsAnalyzerTest {

    private RpmHarmonicsAnalyzer analyzer;
    private int sampleRate;
    private int numSamples;
    /** Deterministyczny szum (seed na test, @Before), bez flake'ów od Math.random(). */
    private static final long NOISE_SEED = 42L;
    private java.util.Random noise;

    @Before
    public void setUp() {
        noise = new java.util.Random(NOISE_SEED);
        analyzer = new RpmHarmonicsAnalyzer();
        sampleRate = DspConstants.SAMPLE_RATE; // 22050
        numSamples = DspConstants.CHUNK_SAMPLES; // 66150 (3.0s)
    }

    @Test
    public void test5400RpmDetection() {
        float[] samples = new float[numSamples];
        float f0 = 90.0f;

        for (int i = 0; i < numSamples; i++) {
            double t = (double) i / sampleRate;
            double signal = 0.35 * Math.sin(2.0 * Math.PI * f0 * t)
                          + 0.22 * Math.sin(2.0 * Math.PI * 2.0 * f0 * t)
                          + 0.15 * Math.sin(2.0 * Math.PI * 3.0 * f0 * t)
                          + 0.10 * Math.sin(2.0 * Math.PI * 4.0 * f0 * t)
                          + 0.05 * Math.sin(2.0 * Math.PI * 6.0 * f0 * t)
                          + 0.02 * (noise.nextDouble() - 0.5);
            samples[i] = (float) signal;
        }

        RpmHarmonicsAnalyzer.RpmResult res = analyzer.analyzeChunk(samples);
        assertTrue("Musi wykryć rotację silnika 5400 RPM", res.hasRotation);
        assertEquals("5400_rpm", res.detectedRpm);
        assertEquals(5400, res.nominalRpm);
        assertFalse("Nie może zgłosić zablokowania przy prawidłowej rotacji", res.hasStallBeep);
        assertTrue(res.rpmConfidence > 0.4f);
    }

    @Test
    public void test7200RpmDetection() {
        float[] samples = new float[numSamples];
        float f0 = 120.0f;

        for (int i = 0; i < numSamples; i++) {
            double t = (double) i / sampleRate;
            double signal = 0.38 * Math.sin(2.0 * Math.PI * f0 * t)
                          + 0.25 * Math.sin(2.0 * Math.PI * 2.0 * f0 * t)
                          + 0.16 * Math.sin(2.0 * Math.PI * 3.0 * f0 * t)
                          + 0.10 * Math.sin(2.0 * Math.PI * 4.0 * f0 * t)
                          + 0.06 * Math.sin(2.0 * Math.PI * 6.0 * f0 * t)
                          + 0.02 * (noise.nextDouble() - 0.5);
            samples[i] = (float) signal;
        }

        RpmHarmonicsAnalyzer.RpmResult res = analyzer.analyzeChunk(samples);
        assertTrue("Musi wykryć rotację silnika 7200 RPM", res.hasRotation);
        assertEquals("7200_rpm", res.detectedRpm);
        assertEquals(7200, res.nominalRpm);
        assertFalse(res.hasStallBeep);
    }

    @Test
    public void testPcFanRejection() {
        float[] samples = new float[numSamples];
        float bpf = 145.0f; // BPF wentylatora PC (nie 90 ani 120 Hz!)

        for (int i = 0; i < numSamples; i++) {
            double t = (double) i / sampleRate;
            double signal = 0.08 * Math.sin(2.0 * Math.PI * bpf * t)
                          + 0.25 * (noise.nextDouble() - 0.5); // dominujący szum turbulentny
            samples[i] = (float) signal;
        }

        RpmHarmonicsAnalyzer.RpmResult res = analyzer.analyzeChunk(samples);
        assertFalse("Wentylator PC nie może być uznany za wirujący dysk HDD", res.hasRotation);
        assertNull(res.detectedRpm);
    }

    @Test
    public void testHumanVoiceRejection() {
        // Głos ludzki ze zmienną wysokością tonu (wibrato 130 Hz z modulacją 5 Hz +/- 15 Hz)
        float[] samples = new float[numSamples];
        double cumulativePhase = 0.0;
        for (int i = 0; i < numSamples; i++) {
            double t = (double) i / sampleRate;
            double instFreq = 130.0 + 15.0 * Math.sin(2.0 * Math.PI * 5.0 * t);
            cumulativePhase += 2.0 * Math.PI * instFreq / sampleRate;
            double vocal = 0.3 * Math.sin(cumulativePhase)
                         + 0.2 * Math.sin(2.0 * cumulativePhase)
                         + 0.15 * Math.sin(3.0 * cumulativePhase);
            samples[i] = (float) vocal;
        }

        RpmHarmonicsAnalyzer.RpmResult res = analyzer.analyzeChunk(samples);
        assertFalse("Głos ludzki z modulacją wibrato nie może być uznany za wirujący dysk HDD", res.hasRotation);
        assertNull(res.detectedRpm);
    }

    @Test
    public void testHumanVoiceVibrato120HzRejection() {
        // Głos ludzki z wibrato dokładnie w paśmie 7200 RPM (120 Hz +/- 15 Hz z modulacją 5 Hz)
        float[] samples = new float[numSamples];
        double cumulativePhase = 0.0;
        for (int i = 0; i < numSamples; i++) {
            double t = (double) i / sampleRate;
            double instFreq = 120.0 + 15.0 * Math.sin(2.0 * Math.PI * 5.0 * t);
            cumulativePhase += 2.0 * Math.PI * instFreq / sampleRate;
            double vocal = 0.35 * Math.sin(cumulativePhase)
                         + 0.25 * Math.sin(2.0 * cumulativePhase)
                         + 0.18 * Math.sin(3.0 * cumulativePhase);
            samples[i] = (float) vocal;
        }

        RpmHarmonicsAnalyzer.RpmResult res = analyzer.analyzeChunk(samples);
        assertFalse("Wibrato mowy ludzkiej 120 Hz nie może być uznane za rotację 7200 RPM", res.hasRotation);
        assertNull(res.detectedRpm);
    }

    @Test
    public void testHumanVoiceVibrato90HzRejection() {
        // Głos ludzki (baryton/bas) z wibrato w paśmie 5400 RPM (90 Hz +/- 10 Hz z modulacją 5 Hz)
        float[] samples = new float[numSamples];
        double cumulativePhase = 0.0;
        for (int i = 0; i < numSamples; i++) {
            double t = (double) i / sampleRate;
            double instFreq = 90.0 + 10.0 * Math.sin(2.0 * Math.PI * 5.0 * t);
            cumulativePhase += 2.0 * Math.PI * instFreq / sampleRate;
            double vocal = 0.35 * Math.sin(cumulativePhase)
                         + 0.22 * Math.sin(2.0 * cumulativePhase)
                         + 0.15 * Math.sin(3.0 * cumulativePhase);
            samples[i] = (float) vocal;
        }

        RpmHarmonicsAnalyzer.RpmResult res = analyzer.analyzeChunk(samples);
        assertFalse("Wibrato mowy ludzkiej 90 Hz nie może być uznane za rotację 5400 RPM", res.hasRotation);
        assertNull(res.detectedRpm);
    }

    @Test
    public void testTwoTonePureMotor5400RpmDetection() {
        // Autentyczny silnik HDD FDB o dominującej fundamentalnej f0 (90 Hz) i 2. harmonicznej 2f0 (180 Hz)
        float[] samples = new float[numSamples];
        float f0 = 90.0f;
        for (int i = 0; i < numSamples; i++) {
            double t = (double) i / sampleRate;
            double signal = 0.30 * Math.sin(2.0 * Math.PI * f0 * t)
                          + 0.18 * Math.sin(2.0 * Math.PI * 2.0 * f0 * t)
                          + 0.01 * (noise.nextDouble() - 0.5);
            samples[i] = (float) signal;
        }

        RpmHarmonicsAnalyzer.RpmResult res = analyzer.analyzeChunk(samples);
        assertTrue("Musi rozpoznać 2-tonowy obrót silnika 5400 RPM (f0 + 2f0)", res.hasRotation);
        assertEquals("5400_rpm", res.detectedRpm);
        assertEquals(5400, res.nominalRpm);
    }

    @Test
    public void testSeizedSpindleStallBeep() {
        float[] samples = new float[numSamples];
        float beepFreq = 1500.0f; // pisk stojana zablokowanego silnika

        for (int i = 0; i < numSamples; i++) {
            double t = (double) i / sampleRate;
            double signal = 0.30 * Math.sin(2.0 * Math.PI * beepFreq * t)
                          + 0.08 * Math.sin(2.0 * Math.PI * 3000.0 * t)
                          + 0.01 * (noise.nextDouble() - 0.5);
            samples[i] = (float) signal;
        }

        RpmHarmonicsAnalyzer.RpmResult res = analyzer.analyzeChunk(samples);
        assertFalse(res.hasRotation);
        assertTrue("Musi wykryć pisk stojana zatartego silnika", res.hasStallBeep);
        assertEquals(1500.0f, res.stallBeepFreqHz, 25.0f);
    }

    @Test
    public void testSilenceRejection() {
        float[] silentSamples = new float[numSamples]; // same zera
        RpmHarmonicsAnalyzer.RpmResult res = analyzer.analyzeChunk(silentSamples);
        assertFalse(res.hasRotation);
        assertFalse(res.hasStallBeep);
        assertNull(res.detectedRpm);
    }

    @Test
    public void testShortBufferZeroPaddingProducesValidSpectrum() {
        // M2: Bufor krótszy niż FFT_SIZE=4096 (np. 2048 próbek) nie może dawać zerowego widma
        int shortLen = 2048;
        float[] shortSamples = new float[shortLen];
        for (int i = 0; i < shortLen; i++) {
            double t = (double) i / sampleRate;
            shortSamples[i] = (float) (0.30 * Math.sin(2.0 * Math.PI * 1500.0 * t));
        }
        RpmHarmonicsAnalyzer.RpmResult res = analyzer.analyzeChunk(shortSamples);
        assertTrue("Krótki bufor < 4096 z piskiem 1500 Hz po zero-paddingu musi wykryć hasStallBeep", res.hasStallBeep);
        assertEquals(1500.0f, res.stallBeepFreqHz, 30.0f);
    }

    // ===== Audyt 2026-12-16: L1 (okna f0), L3 (granica 1050 Hz), M7 (słaby ton) — lustro tests/test_rpm_harmonics_analyzer.py =====

    private static final float BIN_WIDTH_8192 = (float) DspConstants.SAMPLE_RATE / 8192.0f;

    private float[] motorSignal(double f0, long seed) {
        java.util.Random rnd = new java.util.Random(seed);
        double[] amps = {0.35, 0.22, 0.15, 0.10, 0.05};
        int[] mults = {1, 2, 3, 4, 6};
        float[] s = new float[numSamples];
        for (int i = 0; i < numSamples; i++) {
            double t = (double) i / sampleRate;
            double v = 0.0;
            for (int h = 0; h < amps.length; h++) {
                v += amps[h] * Math.sin(2.0 * Math.PI * mults[h] * f0 * t);
            }
            s[i] = (float) (v + 0.01 * rnd.nextGaussian());
        }
        return s;
    }

    private float[] toneInNoise(double freq, double amp, double noiseRms, long seed) {
        java.util.Random rnd = new java.util.Random(seed);
        float[] s = new float[numSamples];
        for (int i = 0; i < numSamples; i++) {
            s[i] = (float) (amp * Math.sin(2.0 * Math.PI * freq * i / sampleRate) + noiseRms * rnd.nextGaussian());
        }
        return s;
    }

    @Test
    public void testF0WindowEdgesDetected() {
        for (double f0 : new double[]{85.6, 94.4}) {
            RpmHarmonicsAnalyzer.RpmResult res = analyzer.analyzeChunk(motorSignal(f0, 1L));
            assertEquals("f0=" + f0, "5400_rpm", res.detectedRpm);
            assertEquals("f0=" + f0, f0, res.f0FoundHz, 0.6);
        }
    }

    @Test
    public void testF0OutsideWindowNotReported() {
        float lo = 85.5f - 0.5f * BIN_WIDTH_8192;
        float hi = 94.5f + 0.5f * BIN_WIDTH_8192;
        for (double f0 : new double[]{83.5, 96.9}) {
            RpmHarmonicsAnalyzer.RpmResult res = analyzer.analyzeChunk(motorSignal(f0, 2L));
            if ("5400_rpm".equals(res.detectedRpm)) {
                assertTrue("f0=" + f0 + ": f0Found=" + res.f0FoundHz + " poza oknem Pythona",
                        res.f0FoundHz >= lo && res.f0FoundHz <= hi);
            }
        }
    }

    @Test
    public void testStallBeepBandEdge1049vs1051() {
        RpmHarmonicsAnalyzer.RpmResult r1049 = analyzer.analyzeChunk(toneInNoise(1049.0, 0.25, 0.01, 3L));
        RpmHarmonicsAnalyzer.RpmResult r1051 = analyzer.analyzeChunk(toneInNoise(1051.0, 0.25, 0.01, 3L));
        assertFalse("1049 Hz nie może być stall beep (f=" + r1049.stallBeepFreqHz + ")", r1049.hasStallBeep);
        assertTrue("1051 Hz musi być stall beep", r1051.hasStallBeep);
        assertTrue(r1051.stallBeepFreqHz >= 1050.0f);
        assertEquals(1051.0f, r1051.stallBeepFreqHz, 1.0f);
    }

    @Test
    public void testWeakStallToneMinus27dbRejected() {
        int hits = 0;
        for (long seed = 0; seed < 20; seed++) {
            if (analyzer.analyzeChunk(toneInNoise(1500.0, 0.003, 0.05, 100L + seed)).hasStallBeep) {
                hits++;
            }
        }
        assertEquals("Ton -27 dB względem szumu nie może dać stall beep", 0, hits);
    }

    @Test
    public void testStrongStallToneStillDetected() {
        int hits = 0;
        for (long seed = 0; seed < 10; seed++) {
            RpmHarmonicsAnalyzer.RpmResult r = analyzer.analyzeChunk(toneInNoise(1500.0, 0.02, 0.05, 200L + seed));
            if (r.hasStallBeep && Math.abs(r.stallBeepFreqHz - 1500.0f) < 3.0f) {
                hits++;
            }
        }
        assertEquals("Ton -11 dB względem szumu musi być wykryty", 10, hits);
    }
}
