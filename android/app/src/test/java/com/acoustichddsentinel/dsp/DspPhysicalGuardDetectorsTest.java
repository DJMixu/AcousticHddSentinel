package com.acoustichddsentinel.dsp;

import org.junit.Before;
import org.junit.Test;

import java.util.Random;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

/**
 * One positive and one negative synthetic case per detector of DspPhysicalGuard
 * (TODO.md: coil whine, city traffic, fan, smart clipping bypass, beeping veto with rotation,
 * enterprise windage 10k/15k RPM, renormalization). Mains hum and peak sharpness live in
 * RpmHarmonicsAnalyzer, not in DspPhysicalGuard, so they are not covered here.
 */
public class DspPhysicalGuardDetectorsTest {

    private static final int SR = DspConstants.SAMPLE_RATE;
    private static final int N = DspConstants.CHUNK_SAMPLES;

    private DspPhysicalGuard guard;

    @Before
    public void setUp() {
        guard = new DspPhysicalGuard();
    }

    // ---------- signal helpers ----------

    private static float[] tones(double[] freqs, double[] amps) {
        float[] s = new float[N];
        for (int i = 0; i < N; i++) {
            double t = (double) i / SR;
            double v = 0.0;
            for (int k = 0; k < freqs.length; k++) v += amps[k] * Math.sin(2.0 * Math.PI * freqs[k] * t);
            s[i] = (float) v;
        }
        return s;
    }

    private static float[] fanSignal() {
        float[] s = new float[N];
        Random rnd = new Random(123);
        for (int i = 0; i < N; i++) {
            double t = (double) i / SR;
            s[i] = (float) (0.15 * Math.sin(2.0 * Math.PI * 180.0 * t)
                    + 0.08 * Math.sin(2.0 * Math.PI * 360.0 * t)
                    + 0.03 * (rnd.nextFloat() - 0.5f));
        }
        return s;
    }

    /** Sparse sharp clicks over quiet broadband noise: impulsive, not a fan. */
    private static float[] clickSignal() {
        float[] s = new float[N];
        Random rnd = new Random(7);
        for (int i = 0; i < N; i++) s[i] = (float) (0.01 * rnd.nextGaussian());
        for (int c = 0; c < 6; c++) {
            int pos = 5000 + c * 10000;
            for (int k = 0; k < 40; k++) {
                s[pos + k] += (float) (0.8 * Math.exp(-k / 6.0) * Math.sin(2.0 * Math.PI * 3000.0 * k / SR + 0.3));
            }
        }
        return s;
    }

    private static float[] clippedBass() {
        float[] s = new float[N];
        for (int i = 0; i < N; i++) {
            float v = (float) (1.8 * Math.sin(2.0 * Math.PI * 150.0 * i / SR));
            s[i] = Math.max(-0.98f, Math.min(0.98f, v));
        }
        return s;
    }

    private static float[] crashStop() {
        float[] s = new float[N];
        Random rnd = new Random(42);
        for (int i = 0; i < N; i++) {
            double t = (double) i / SR;
            s[i] = (float) (0.12 * (Math.sin(2.0 * Math.PI * 4800.0 * t) + Math.sin(2.0 * Math.PI * 7200.0 * t))
                    + 0.05 * (rnd.nextFloat() - 0.5f));
        }
        for (int p = 0; p < 30; p++) {
            int pos = 1000 + p * 2000;
            for (int k = 0; k < 50 && pos + k < N; k++) s[pos + k] = (k % 2 == 0) ? 0.99f : -0.99f;
        }
        return s;
    }

    private static float[] windage(double f0, double vibDevHz, double vibRateHz) {
        Random rnd = new Random(0);
        double[] amps = {0.20, 0.12, 0.09, 0.06, 0.04};
        float[] s = new float[N];
        double phase = 0.0;
        for (int i = 0; i < N; i++) {
            double t = (double) i / SR;
            phase += 2.0 * Math.PI * (f0 + vibDevHz * Math.sin(2.0 * Math.PI * vibRateHz * t)) / SR;
            double v = 0.0;
            for (int h = 0; h < amps.length; h++) v += amps[h] * Math.sin((h + 1) * phase);
            s[i] = (float) (v + 0.01 * rnd.nextGaussian());
        }
        return s;
    }

    private static RpmHarmonicsAnalyzer.RpmResult rpm(boolean rotation) {
        return rotation
                ? new RpmHarmonicsAnalyzer.RpmResult(true, "7200_rpm", 7200, 0.90f, 120.0f, false, 0.0f, 0.15f)
                : new RpmHarmonicsAnalyzer.RpmResult(false, null, 0, 0f, 0f, false, 0f, 0.14f);
    }

    private static float sum(float[] p) {
        float s = 0f;
        for (float v : p) s += v;
        return s;
    }

    // ---------- coil whine ----------

    @Test
    public void coilWhinePositiveNarrowbandMelBandVetoesScratching() {
        float[] samples = tones(new double[]{3200.0}, new double[]{0.15});
        float[] flat = new float[DspConstants.TENSOR_FLAT_SIZE];
        for (int t = 0; t < DspConstants.TIME_STEPS; t++) {
            for (int m = 0; m < DspConstants.N_MELS; m++) {
                flat[m * DspConstants.TIME_STEPS + t] = (m == 80 || m == 81) ? 6.0f : -1.0f;
            }
        }
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.05f, 0.05f, 0.10f, 0.80f}, samples, flat, null, 0.10f, null);
        assertTrue(r.isCoilWhine);
        assertTrue(r.vetoScratching);
    }

    @Test
    public void coilWhineNegativeBroadbandRandomMel() {
        float[] samples = tones(new double[]{3200.0}, new double[]{0.15});
        float[] flat = new float[DspConstants.TENSOR_FLAT_SIZE];
        Random rnd = new Random(5);
        for (int i = 0; i < flat.length; i++) flat[i] = (float) rnd.nextGaussian();
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.05f, 0.05f, 0.10f, 0.80f}, samples, flat, null, 0.10f, null);
        assertFalse("Random broadband Mel must not be coil whine", r.isCoilWhine);
    }

    // ---------- city traffic ----------

    @Test
    public void cityTrafficPositiveLowRumbleVetoesWeakScratching() {
        float[] samples = tones(new double[]{70.0, 140.0, 210.0}, new double[]{0.20, 0.10, 0.05});
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.10f, 0.10f, 0.50f, 0.30f}, samples, null, null);
        assertTrue(r.isCityTrafficNoise);
        assertTrue("Scratching < 0.40 under city noise must be vetoed", r.vetoScratching);
    }

    @Test
    public void cityTrafficNegativeHighFrequencyTone() {
        float[] samples = tones(new double[]{4800.0, 6200.0}, new double[]{0.10, 0.08});
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.10f, 0.10f, 0.50f, 0.30f}, samples, null, null);
        assertFalse(r.isCityTrafficNoise);
    }

    // ---------- fan / purifier ----------

    @Test
    public void fanPositiveVetoesClicking() {
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.05f, 0.85f, 0.05f, 0.05f}, fanSignal(), null, null);
        assertTrue(r.isAerodynamicFanOrPurifier);
        assertTrue(r.vetoClicking);
    }

    @Test
    public void fanNegativeImpulsiveClicks() {
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.05f, 0.85f, 0.05f, 0.05f}, clickSignal(), null, null);
        assertFalse("Impulsive clicks must not be classified as fan", r.isAerodynamicFanOrPurifier);
        assertFalse("Real impulsive clicks must not be vetoed", r.vetoClicking);
    }

    // ---------- clipping + smart bypass (od 2026-12-21 tylko flagi diagnostyczne, bez weta) ----------

    @Test
    public void smartBypassPositiveCrashStopKeepsScratching() {
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.05f, 0.05f, 0.10f, 0.80f}, crashStop(), null, null);
        assertTrue(r.isMicrophoneClipped);
        assertTrue(r.smartClippingBypass);
        assertFalse(r.vetoScratching);
    }

    @Test
    public void smartBypassNegativeClippedBassIsVetoed() {
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.05f, 0.05f, 0.10f, 0.80f}, clippedBass(), null, null);
        assertTrue(r.isMicrophoneClipped);
        assertFalse(r.smartClippingBypass);
        // Weto z innej reguły (wąskopasmowy ton), nie z clippingu.
        assertTrue(r.vetoScratching);
    }

    @Test
    public void clippingNegativeQuietSignalBelowPeakFloor() {
        // peak < 0.35 -> never clipped
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.05f, 0.05f, 0.10f, 0.80f}, crashStopScaled(0.3f), null, null);
        assertFalse(r.isMicrophoneClipped);
    }

    private static float[] crashStopScaled(float gain) {
        float[] s = crashStop();
        for (int i = 0; i < s.length; i++) s[i] *= gain;
        return s;
    }

    // ---------- beeping veto with rotation ----------

    private static float[] modulatedBeep() {
        float[] s = new float[N];
        for (int i = 0; i < N; i++) {
            double t = (double) i / SR;
            double env = 0.5 + 0.5 * Math.sin(2.0 * Math.PI * 6.0 * t);
            s[i] = (float) (env * (0.20 * Math.sin(2.0 * Math.PI * 700.0 * t)
                    + 0.15 * Math.sin(2.0 * Math.PI * 3800.0 * t)));
        }
        return s;
    }

    @Test
    public void beepingVetoPositiveWithRotation() {
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.85f, 0.05f, 0.05f, 0.05f}, modulatedBeep(), null, rpm(true));
        assertTrue(r.vetoBeeping);
        assertTrue(r.sanitizedProbs[0] <= 0.02f);
    }

    @Test
    public void beepingVetoNegativeWithoutRotation() {
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.85f, 0.05f, 0.05f, 0.05f}, modulatedBeep(), null, rpm(false));
        assertFalse(r.vetoBeeping);
        assertTrue(r.sanitizedProbs[0] >= 0.80f);
    }

    // ---------- enterprise windage 10k / 15k RPM ----------

    @Test
    public void windage10kPositiveVetoesScratching() {
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.10f, 0.10f, 0.20f, 0.60f}, windage(166.7, 0.0, 0.0), null, null);
        assertTrue(r.isEnterpriseSpindleWindage);
        assertTrue(r.vetoScratching);
    }

    @Test
    public void windage15kPositive() {
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.10f, 0.10f, 0.20f, 0.60f}, windage(250.0, 0.0, 0.0), null, null);
        assertTrue(r.isEnterpriseSpindleWindage);
    }

    @Test
    public void windageNegativeOffCandidateF0() {
        // 200 Hz comb is neither 166.7 Hz (10k) nor 250 Hz (15k)
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.10f, 0.10f, 0.20f, 0.60f}, windage(200.0, 0.0, 0.0), null, null);
        assertFalse(r.isEnterpriseSpindleWindage);
    }

    @Test
    public void windageNotCheckedWhenScratchingNotDominant() {
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(
                new float[]{0.10f, 0.60f, 0.20f, 0.10f}, windage(166.7, 0.0, 0.0), null, null);
        assertFalse(r.isEnterpriseSpindleWindage);
    }

    // ---------- renormalization ----------

    @Test
    public void renormalizationVetoMassMovesToNormalAndSumsToOne() {
        float[] raw = new float[]{0.05f, 0.85f, 0.05f, 0.05f};
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(raw, fanSignal(), null, null);
        assertTrue(r.vetoClicking);
        assertEquals(1.0f, sum(r.sanitizedProbs), 1e-5f);
        // Vetoed mass of every vetoed class (p - 0.01) goes to normal before renormalization
        float expectedNormal = raw[2] + (raw[1] - 0.01f)
                + (r.vetoBeeping ? raw[0] - 0.01f : 0f)
                + (r.vetoScratching ? raw[3] - 0.01f : 0f);
        assertEquals(expectedNormal / sum(raw), r.sanitizedProbs[2], 1e-4f);
        assertEquals(0.01f / sum(raw), r.sanitizedProbs[1], 1e-5f);
    }

    @Test
    public void renormalizationScalesUnnormalizedInputWithoutVeto() {
        // No veto (stall beep without rotation): probabilities are only rescaled to sum 1
        float[] samples = tones(new double[]{1500.0, 3000.0}, new double[]{0.25, 0.08});
        RpmHarmonicsAnalyzer.RpmResult stall =
                new RpmHarmonicsAnalyzer.RpmResult(false, null, 0, 0f, 0f, true, 1500.0f, 0.15f);
        float[] raw = new float[]{1.6f, 0.0f, 0.4f, 0.0f};
        DspPhysicalGuard.SanitizationResult r = guard.sanitizeProbabilities(raw, samples, null, stall);
        assertFalse(r.vetoBeeping);
        assertFalse(r.vetoClicking);
        assertFalse(r.vetoScratching);
        assertEquals(1.0f, sum(r.sanitizedProbs), 1e-5f);
        assertEquals(0.8f, r.sanitizedProbs[0], 1e-5f);
        assertEquals(0.2f, r.sanitizedProbs[2], 1e-5f);
    }
}
