package com.acoustichddsentinel.dsp;

import org.junit.Before;
import org.junit.Test;

import java.util.Random;

import static org.junit.Assert.*;

/**
 * Pozytywne i negatywne przypadki syntetyczne (22050 Hz, deterministyczny szum) dla detektorów
 * RpmHarmonicsAnalyzer, których nie pokrywa RpmHarmonicsAnalyzerTest:
 * przydźwięk sieci 50/60 Hz, bramka ostrości piku f0 (sharpness >= 6.0), grzebień 10000 RPM,
 * stacjonarność f0 dla liniowego glissanda (głos) oraz f0 poza oknem 7200/10000 RPM.
 */
public class RpmHarmonicsAnalyzerDetectorsTest {

    private static final int SR = DspConstants.SAMPLE_RATE;
    private static final int N = DspConstants.CHUNK_SAMPLES;

    private RpmHarmonicsAnalyzer analyzer;

    @Before
    public void setUp() {
        analyzer = new RpmHarmonicsAnalyzer();
    }

    /** Suma tonów (częstotliwość, amplituda) + szum gaussowski o danym RMS, deterministycznie. */
    private static float[] tones(double[][] fa, double noiseRms, long seed) {
        Random rnd = new Random(seed);
        float[] s = new float[N];
        for (int i = 0; i < N; i++) {
            double t = (double) i / SR;
            double v = 0.0;
            for (double[] p : fa) {
                v += p[1] * Math.sin(2.0 * Math.PI * p[0] * t);
            }
            s[i] = (float) (v + noiseRms * rnd.nextGaussian());
        }
        return s;
    }

    /** Grzebień silnika: f0 + harmoniczne 2..6 o malejącej amplitudzie. */
    private static float[] motorComb(double f0, long seed) {
        return tones(new double[][]{
                {f0, 0.30}, {2 * f0, 0.20}, {3 * f0, 0.12}, {4 * f0, 0.08}, {5 * f0, 0.05}, {6 * f0, 0.04}
        }, 0.01, seed);
    }

    // ---------- grzebień 10000 RPM ----------

    @Test
    public void comb10000RpmDetected() {
        RpmHarmonicsAnalyzer.RpmResult r = analyzer.analyzeChunk(motorComb(166.67, 11L));
        assertTrue("Grzebień 166.67 Hz musi dać rotację", r.hasRotation);
        assertEquals("10000_rpm", r.detectedRpm);
        assertEquals(10000, r.nominalRpm);
        assertEquals(166.67, r.f0FoundHz, 1.0);
    }

    @Test
    public void digitalSilenceInSubwindowDoesNotConfirmRotation() {
        // Pełny sygnał daje rotację; 0.2 s cyfrowej ciszy w podoknie testu stacjonarności ją odbiera (jak w Pythonie)
        for (double startS : new double[]{0.0, 1.41}) {
            float[] s = motorComb(120.0, 13L);
            assertTrue(analyzer.analyzeChunk(s).hasRotation);
            int a = (int) (startS * 22050);
            java.util.Arrays.fill(s, a, a + 4410, 0f);
            assertFalse("cisza od " + startS + " s", analyzer.analyzeChunk(s).hasRotation);
        }
    }

    @Test
    public void broadbandNoiseHasNoComb() {
        RpmHarmonicsAnalyzer.RpmResult r = analyzer.analyzeChunk(tones(new double[0][], 0.05, 12L));
        assertFalse("Biały szum nie może dać rotacji", r.hasRotation);
        assertNull(r.detectedRpm);
    }

    // ---------- przydźwięk sieci 50/60 Hz ----------

    @Test
    public void mains60HzSeriesRejectedAs7200() {
        // 60 Hz i harmoniczne (120, 180, 240, 300, 360...) z dominującym 60 Hz: wygląda jak grzebień 7200 RPM
        float[] s = tones(new double[][]{
                {60, 0.40}, {120, 0.25}, {180, 0.15}, {240, 0.10}, {300, 0.08}, {360, 0.06}, {480, 0.04}, {720, 0.03}
        }, 0.01, 21L);
        RpmHarmonicsAnalyzer.RpmResult r = analyzer.analyzeChunk(s);
        assertNotEquals("Przydźwięk 60 Hz nie może być raportowany jako 7200 RPM", "7200_rpm", r.detectedRpm);
    }

    @Test
    public void comb7200WithoutMainsStillDetected() {
        RpmHarmonicsAnalyzer.RpmResult r = analyzer.analyzeChunk(motorComb(120.0, 22L));
        assertEquals("7200_rpm", r.detectedRpm);
    }

    @Test
    public void comb7200WithWeak60HzStillDetected() {
        // 60 Hz obecne, ale < 0.75 * pik f0: bramka sieci nie może zablokować prawdziwego silnika
        float[] s = tones(new double[][]{
                {60, 0.03}, {120, 0.30}, {240, 0.20}, {360, 0.12}, {480, 0.08}, {600, 0.05}, {720, 0.04}
        }, 0.01, 23L);
        RpmHarmonicsAnalyzer.RpmResult r = analyzer.analyzeChunk(s);
        assertEquals("7200_rpm", r.detectedRpm);
    }

    @Test
    public void mains50HzSeriesRejectedAs15000() {
        // 50 Hz i harmoniczne (100 ... 250 ... 500): 250 Hz to f0 dla 15000 RPM
        float[] s = tones(new double[][]{
                {50, 0.40}, {100, 0.30}, {150, 0.15}, {200, 0.12}, {250, 0.10}, {500, 0.06}, {750, 0.04},
                {1000, 0.03}, {1250, 0.02}
        }, 0.01, 24L);
        RpmHarmonicsAnalyzer.RpmResult r = analyzer.analyzeChunk(s);
        assertNotEquals("Przydźwięk 50 Hz nie może być raportowany jako 15000 RPM", "15000_rpm", r.detectedRpm);
    }

    @Test
    public void comb15000WithoutMainsDetected() {
        RpmHarmonicsAnalyzer.RpmResult r = analyzer.analyzeChunk(motorComb(250.0, 25L));
        assertEquals("15000_rpm", r.detectedRpm);
    }

    // ---------- bramka ostrości f0 (ścieżka single2ndHarmonicComb: tylko f0 + 2. harmoniczna) ----------

    @Test
    public void sharpF0WithOnly2ndHarmonicDetected() {
        float[] s = tones(new double[][]{{166.67, 0.30}, {333.34, 0.20}}, 0.01, 31L);
        RpmHarmonicsAnalyzer.RpmResult r = analyzer.analyzeChunk(s);
        assertEquals("Ostry f0 + 2. harmoniczna musi przejść bramkę sharpness >= 6", "10000_rpm", r.detectedRpm);
    }

    @Test
    public void bluntF0WithOnly2ndHarmonicRejected() {
        // f0 rozmyty na ~+-5 Hz (gęsty klaster tonów): stosunek piku do binów +-2 spada poniżej 6
        double f0 = 166.67;
        double[][] fa = new double[12][];
        int k = 0;
        for (double d = -5.0; d <= 5.01; d += 1.0) {
            fa[k++] = new double[]{f0 + d, 0.06};
        }
        fa[k] = new double[]{2 * f0, 0.20};
        double[][] used = java.util.Arrays.copyOf(fa, k + 1);
        RpmHarmonicsAnalyzer.RpmResult r = analyzer.analyzeChunk(tones(used, 0.01, 32L));
        assertNotEquals("Tępy f0 z samą 2. harmoniczną nie może dać 10000 RPM", "10000_rpm", r.detectedRpm);
    }

    // ---------- stacjonarność f0 (glissando głosu) ----------

    /** Liniowe glissando f0 -> f1 z harmonicznymi 2..4 (faza całkowana). */
    private static float[] glide(double f0, double f1, long seed) {
        Random rnd = new Random(seed);
        float[] s = new float[N];
        double phase = 0.0;
        for (int i = 0; i < N; i++) {
            double f = f0 + (f1 - f0) * i / (double) N;
            phase += 2.0 * Math.PI * f / SR;
            s[i] = (float) (0.30 * Math.sin(phase) + 0.20 * Math.sin(2 * phase)
                    + 0.12 * Math.sin(3 * phase) + 0.08 * Math.sin(4 * phase) + 0.01 * rnd.nextGaussian());
        }
        return s;
    }

    @Test
    public void stationarityAcceptsSteadyTone() {
        float[] s = motorComb(120.0, 41L);
        assertTrue(analyzer.verifyTemporalPitchStationarity(s, 0f, 120.0f));
    }

    @Test
    public void stationarityRejectsVoiceGlide() {
        float[] s = glide(116.0, 124.0, 42L);
        assertFalse("Glissando 116->124 Hz nie jest stacjonarne",
                analyzer.verifyTemporalPitchStationarity(s, 0f, 120.0f));
    }

    @Test
    public void voiceGlideNotReportedAsRotation() {
        RpmHarmonicsAnalyzer.RpmResult r = analyzer.analyzeChunk(glide(116.0, 124.0, 43L));
        assertFalse("Glissando głosu nie może dać rotacji", r.hasRotation);
    }

    @Test
    public void stationaritySkippedForShortBuffer() {
        // < 2.5 s: sprawdzenie pomijane (true) zgodnie z kontraktem
        float[] s = new float[(int) (SR * 2.0)];
        assertTrue(analyzer.verifyTemporalPitchStationarity(s, 0f, 120.0f));
    }

    // ---------- f0 poza oknem nie jest raportowany ----------

    @Test
    public void f0Outside7200WindowNotReportedAs7200() {
        for (double f0 : new double[]{108.0, 132.0}) {
            RpmHarmonicsAnalyzer.RpmResult r = analyzer.analyzeChunk(motorComb(f0, 51L));
            assertNotEquals("f0=" + f0, "7200_rpm", r.detectedRpm);
        }
    }

    @Test
    public void f0Outside10000WindowNotReportedAs10000() {
        for (double f0 : new double[]{152.0, 181.0}) {
            RpmHarmonicsAnalyzer.RpmResult r = analyzer.analyzeChunk(motorComb(f0, 52L));
            assertNotEquals("f0=" + f0, "10000_rpm", r.detectedRpm);
        }
    }

    @Test
    public void reportedF0AlwaysInsideItsWindow() {
        double[][] windows = {{5400, 90.0, 4.5}, {7200, 120.0, 6.0}, {10000, 166.67, 6.0}, {15000, 250.0, 6.5}};
        double bw = (double) SR / 8192;
        for (double f0 = 80.0; f0 <= 260.0; f0 += 7.3) {
            RpmHarmonicsAnalyzer.RpmResult r = analyzer.analyzeChunk(motorComb(f0, 53L));
            if (!r.hasRotation) {
                continue;
            }
            boolean matched = false;
            for (double[] w : windows) {
                if ((int) w[0] == r.nominalRpm) {
                    matched = true;
                    assertTrue("f0=" + f0 + " -> " + r.detectedRpm + " f0Found=" + r.f0FoundHz,
                            Math.abs(r.f0FoundHz - w[1]) <= w[2] + 0.5 * bw);
                }
            }
            assertTrue("nieznane RPM " + r.nominalRpm, matched);
        }
    }
}
