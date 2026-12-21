package com.acoustichddsentinel.dsp;

import org.junit.Before;
import org.junit.Test;

import java.util.Random;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

/**
 * Zestaw testów jednostkowych dla klasy DspPhysicalGuard w czystej Javie 17 (JUnit 4).
 * Weryfikuje twarde reguły weta fizycznego (ADR-001):
 * 1. Odrzucanie fałszywego klikania (clicking) przy jednostajnym szumie wentylatora PC / oczyszczacza.
 * 2. Odrzucanie fałszywego tarcia (scratching) przy przesterowaniu mikrofonu (hard clipping).
 * 3. Działanie Smart Clipping Bypass przy autentycznym zderzeniu głowic (Crash Stop).
 * 4. Ochrona pisku stojana (stall beep) zatartego silnika przy braku obrotów.
 * 5. Weto dla pisku stojana (beeping), gdy wykryto potwierdzoną rotację wrzeciona (5400/7200 RPM).
 * 6. Weto i zerowanie prawdopodobieństwa awarii dla cichych ramek (RMS < 0.002).
 */
public class DspPhysicalGuardTest {

    private DspPhysicalGuard guard;
    private static final int SR = DspConstants.SAMPLE_RATE; // 22050 Hz
    private static final int N_SAMPLES = DspConstants.CHUNK_SAMPLES; // 66150 (3.0s)

    @Before
    public void setUp() {
        guard = new DspPhysicalGuard();
    }

    @Test
    public void testFanNoiseVetoesClicking() {
        // Syntetyczny szum wentylatora PC: niskie pasmo (150-400 Hz), niski Crest Factor, brak transjentów
        float[] samples = new float[N_SAMPLES];
        Random rnd = new Random(123);
        for (int i = 0; i < N_SAMPLES; i++) {
            float t = (float) i / SR;
            // Dominuje łagodny ton łopatek 180 Hz oraz szum o niskiej dynamice
            samples[i] = (float) (0.15 * Math.sin(2.0 * Math.PI * 180.0 * t)
                    + 0.08 * Math.sin(2.0 * Math.PI * 360.0 * t)
                    + 0.03 * (rnd.nextFloat() - 0.5f));
        }

        float[] rawProbs = new float[]{0.05f, 0.85f, 0.05f, 0.05f}; // fałszywy alarm CNN: clicking = 0.85
        DspPhysicalGuard.SanitizationResult res = guard.sanitizeProbabilities(rawProbs, samples, null, null);

        assertNotNull("Wynik sanityzacji nie może być null", res);
        assertTrue("Sygnał musi zostać zakwalifikowany jako wentylator/oczyszczacz", res.isAerodynamicFanOrPurifier);
        assertTrue("Weto CLICKING musi być nałożone na szum wentylatora", res.vetoClicking);
        assertTrue("Prawdopodobieństwo clicking musi zostać zredukowane <= 0.02", res.sanitizedProbs[1] <= 0.02f);
        assertTrue("Prawdopodobieństwo klasy normal musi zostać podniesione >= 0.80", res.sanitizedProbs[2] >= 0.80f);
    }

    @Test
    public void testNanNormalProbabilityKeepsVetoMassFinite() {
        // NaN w klasie normal nie może zniszczyć masy przeniesionej przez weto CLICKING
        float[] samples = new float[N_SAMPLES];
        Random rnd = new Random(123);
        for (int i = 0; i < N_SAMPLES; i++) {
            float t = (float) i / SR;
            samples[i] = (float) (0.15 * Math.sin(2.0 * Math.PI * 180.0 * t)
                    + 0.08 * Math.sin(2.0 * Math.PI * 360.0 * t)
                    + 0.03 * (rnd.nextFloat() - 0.5f));
        }

        float[] rawProbs = new float[]{0.05f, 0.85f, Float.NaN, 0.05f};
        DspPhysicalGuard.SanitizationResult res = guard.sanitizeProbabilities(rawProbs, samples, null, null);

        assertNotNull(res);
        assertTrue("Weto CLICKING musi być nałożone na szum wentylatora", res.vetoClicking);
        float sum = 0f;
        for (float p : res.sanitizedProbs) {
            assertTrue("Wynik sanityzacji musi być skończony: " + p, Float.isFinite(p));
            sum += p;
        }
        assertEquals("Prawdopodobieństwa muszą sumować się do 1", 1.0f, sum, 1e-4f);
        assertTrue("Masa weta musi trafić do klasy normal (" + res.sanitizedProbs[2] + ")",
                res.sanitizedProbs[2] >= 0.80f);
    }

    @Test
    public void testMicrophoneClippingVetoesScratching() {
        // Przesterowany sygnał basowy (np. dmuchnięcie w mikrofon lub uderzenie w obudowę telefonu)
        // Cechy: peak >= 0.35, > 2% próbek obciętych na granicy nasycenia, ale brak wysokich częstotliwości (>4 kHz)
        float[] samples = new float[N_SAMPLES];
        for (int i = 0; i < N_SAMPLES; i++) {
            float t = (float) i / SR;
            float rawVal = (float) (1.8 * Math.sin(2.0 * Math.PI * 150.0 * t)); // silna amplituda powodująca obcięcie
            if (rawVal > 0.98f) samples[i] = 0.98f;
            else if (rawVal < -0.98f) samples[i] = -0.98f;
            else samples[i] = rawVal;
        }

        float[] rawProbs = new float[]{0.05f, 0.05f, 0.05f, 0.85f}; // fałszywy alarm CNN: scratching = 0.85
        DspPhysicalGuard.SanitizationResult res = guard.sanitizeProbabilities(rawProbs, samples, null, null);

        assertNotNull(res);
        assertTrue("Przesterowanie mikrofonu musi zostać wykryte", res.isMicrophoneClipped);
        assertFalse("Smart Clipping Bypass NIE może być aktywny przy braku energii >4 kHz", res.smartClippingBypass);
        // Od 2026-12-21 clipping nie weta; weto pochodzi z innej reguły (wąskopasmowy przesterowany ton).
        assertTrue("Weto SCRATCHING (inna reguła niż clipping) musi zostać nałożone", res.vetoScratching);
        assertTrue("Prawdopodobieństwo scratching musi spaść <= 0.02", res.sanitizedProbs[3] <= 0.02f);
        assertTrue("Prawdopodobieństwo normal musi zostać zrekompensowane", res.sanitizedProbs[2] >= 0.80f);
    }

    @Test
    public void testSmartClippingBypassPreservesScratchingOnHighCrestAndHighFreq() {
        // Katastrofalne tarcie głowic o wirujący talerz (Crash Stop / Severe Head Crash):
        // 1. Ekstremalny Crest Factor (>= 4.5)
        // 2. Bardzo wysoki udział energii w paśmie tarcia >4 kHz (> 18%)
        // 3. Występowanie clippingu przetwornika ADC
        float[] samples = new float[N_SAMPLES];
        Random rnd = new Random(42);
        for (int i = 0; i < N_SAMPLES; i++) {
            float t = (float) i / SR;
            // Silne tarcie wysokoczęstotliwościowe 4.8 kHz i 7.2 kHz
            samples[i] = (float) (0.12 * (Math.sin(2.0 * Math.PI * 4800.0 * t) + Math.sin(2.0 * Math.PI * 7200.0 * t))
                    + 0.05 * (rnd.nextFloat() - 0.5f));
        }

        // Dodanie ostrych impulsów uderzeniowych z obcięciem nasycenia (> 2% próbek)
        for (int p = 0; p < 30; p++) {
            int pos = 1000 + p * 2000;
            for (int k = 0; k < 50; k++) {
                if (pos + k < N_SAMPLES) {
                    samples[pos + k] = (k % 2 == 0) ? 0.99f : -0.99f;
                }
            }
        }

        float[] rawProbs = new float[]{0.05f, 0.05f, 0.10f, 0.80f}; // scratching = 0.80
        DspPhysicalGuard.SanitizationResult res = guard.sanitizeProbabilities(rawProbs, samples, null, null);

        assertNotNull(res);
        assertTrue("Sygnał uderzeniowy musi wykazać przesterowanie", res.isMicrophoneClipped);
        assertTrue("Smart Clipping Bypass MUSI zadziałać dla ostrego tarcia (CF >= 4.5 & HighFreq > 18%)", res.smartClippingBypass);
        assertFalse("Weto scratching NIE może być nałożone przy prawdziwym Crash Stopie", res.vetoScratching);
        assertTrue("Prawdopodobieństwo awarii scratching musi pozostać wysokie", res.sanitizedProbs[3] >= 0.70f);
    }

    @Test
    public void testSeizedSpindleStallBeepProtected() {
        // Pisk zatartego stojana silnika wrzeciona (1500 Hz): brak rotacji, obecny pisk stojana > 1050 Hz
        float[] samples = new float[N_SAMPLES];
        for (int i = 0; i < N_SAMPLES; i++) {
            float t = (float) i / SR;
            samples[i] = (float) (0.25 * Math.sin(2.0 * Math.PI * 1500.0 * t)
                    + 0.08 * Math.sin(2.0 * Math.PI * 3000.0 * t));
        }

        RpmHarmonicsAnalyzer.RpmResult rpmRes = new RpmHarmonicsAnalyzer.RpmResult(
                false,        // brak rotacji wrzeciona
                null,
                0,
                0.0f,
                0.0f,
                true,         // obecny pisk stojana
                1500.0f,      // częstotliwość pisku stojana
                0.15f
        );

        float[] rawProbs = new float[]{0.85f, 0.05f, 0.05f, 0.05f}; // beeping = 0.85
        DspPhysicalGuard.SanitizationResult res = guard.sanitizeProbabilities(rawProbs, samples, null, rpmRes);

        assertNotNull(res);
        assertFalse("Pisk stojana (beeping) bez rotacji NIE MOŻE być zawetowany", res.vetoBeeping);
        assertTrue("Prawdopodobieństwo beeping musi pozostać wysokie (>= 0.80)", res.sanitizedProbs[0] >= 0.80f);
    }

    @Test
    public void testNormalSpindleRotationVetoesBeeping() {
        // Prawidłowo wirujący dysk 7200 RPM: rotacja wrzeciona potwierdzona przez analizator harmonicznych
        float[] samples = new float[N_SAMPLES];
        for (int i = 0; i < N_SAMPLES; i++) {
            float t = (float) i / SR;
            samples[i] = (float) (0.20 * Math.sin(2.0 * Math.PI * 120.0 * t)
                    + 0.12 * Math.sin(2.0 * Math.PI * 240.0 * t)
                    + 0.08 * Math.sin(2.0 * Math.PI * 360.0 * t));
        }

        RpmHarmonicsAnalyzer.RpmResult rpmRes = new RpmHarmonicsAnalyzer.RpmResult(
                true,         // potwierdzona prawidłowa rotacja silnika
                "7200_rpm",
                7200,
                0.90f,
                120.0f,
                false,        // brak pisku stojana
                0.0f,
                0.15f
        );

        // Fałszywy alarm CNN na klasę beeping (np. z powodu piszczącej cewki VRM w tle)
        float[] rawProbs = new float[]{0.80f, 0.05f, 0.10f, 0.05f};
        DspPhysicalGuard.SanitizationResult res = guard.sanitizeProbabilities(rawProbs, samples, null, rpmRes);

        assertNotNull(res);
        assertTrue("Weto BEEPING musi zostać nałożone, gdy silnik normalnie wiruje", res.vetoBeeping);
        assertTrue("Prawdopodobieństwo beeping musi spaść <= 0.02", res.sanitizedProbs[0] <= 0.02f);
        assertTrue("Prawdopodobieństwo klasy normal musi wzrosnąć >= 0.80", res.sanitizedProbs[2] >= 0.80f);
    }

    @Test
    public void testLowRmsSilenceRejection() {
        // Cichy sygnał o energii RMS poniżej progu ciszy (RMS < 0.002)
        float[] silentSamples = new float[N_SAMPLES];
        for (int i = 0; i < N_SAMPLES; i++) {
            silentSamples[i] = 0.0003f; // RMS ≈ 0.0003 < 0.002
        }

        // Wejściowe prawdopodobieństwa symulujące fałszywy alarm w ciszy
        float[] rawProbs = new float[]{0.30f, 0.30f, 0.10f, 0.30f};
        DspPhysicalGuard.SanitizationResult res = guard.sanitizeProbabilities(rawProbs, silentSamples, null, null);

        assertNotNull(res);
        float faultProb = res.sanitizedProbs[0] + res.sanitizedProbs[1] + res.sanitizedProbs[3];
        assertEquals("Sygnał w ciszy musi zachować dokładnie 0.0 prawdopodobieństwa awarii", 0.0f, faultProb, 1e-6f);
        assertEquals("Sygnał w ciszy musi mieć 100% prawdopodobieństwa klasy normal", 1.0f, res.sanitizedProbs[2], 1e-6f);
    }

    @Test
    public void testPureSineAbove035DoesNotTriggerFalseClipping() {
        // H3: Czysta sinusoida o peak >= 0.35f (zarówno 120 Hz jak i 1500 Hz) NIE może wyzwalać fałszywego clippingu
        int[] freqs = new int[]{120, 1500};
        for (int freq : freqs) {
            float[] sine = new float[N_SAMPLES];
            for (int i = 0; i < N_SAMPLES; i++) {
                sine[i] = (float) (0.50 * Math.sin(2.0 * Math.PI * freq * i / SR));
            }
            float[] rawProbs = new float[]{0.05f, 0.05f, 0.10f, 0.80f};
            DspPhysicalGuard.SanitizationResult res = guard.sanitizeProbabilities(rawProbs, sine, null, null);
            assertFalse("Czysta sinusoida " + freq + " Hz (peak=0.50) nie może być uznana za clipped", res.isMicrophoneClipped);
        }
    }

    @Test
    public void testBeepingWithoutStallPeak1050To3500NotVetoed() {
        // C4: Sygnał beeping/stiction (np. modulowany pisk > 3500 Hz / 700 Hz stiction bez piku 1050-3500 Hz)
        // bez potwierdzonej rotacji i bez zakłócenia OOD NIE może być wetowany
        float[] samples = new float[N_SAMPLES];
        for (int i = 0; i < N_SAMPLES; i++) {
            double t = (double) i / SR;
            double env = 0.5 + 0.5 * Math.sin(2.0 * Math.PI * 6.0 * t);
            samples[i] = (float) (env * (0.20 * Math.sin(2.0 * Math.PI * 700.0 * t)
                    + 0.15 * Math.sin(2.0 * Math.PI * 3800.0 * t)));
        }
        RpmHarmonicsAnalyzer.RpmResult rpmRes = new RpmHarmonicsAnalyzer.RpmResult(
                false, null, 0, 0f, 0f, false, 0f, 0.14f
        );
        float[] rawProbs = new float[]{0.85f, 0.05f, 0.05f, 0.05f};
        DspPhysicalGuard.SanitizationResult res = guard.sanitizeProbabilities(rawProbs, samples, null, rpmRes);

        assertFalse("Beeping bez piku 1050-3500 Hz (brak rotacji i OOD) nie może być bezwarunkowo wetowany", res.vetoBeeping);
        assertTrue("Prawdopodobieństwo beeping musi pozostać >= 0.80", res.sanitizedProbs[0] >= 0.80f);
    }

    @Test
    public void testSilenceGateNotBypassedByRawRmsBelow0002() {
        // H3: Nawet jeśli sygnał został podbity do RMS=0.025, rawRms < 0.002 uruchamia bramkę ciszy ADR-001
        float[] boostedSamples = new float[N_SAMPLES];
        for (int i = 0; i < N_SAMPLES; i++) {
            boostedSamples[i] = (float) (0.035 * Math.sin(2.0 * Math.PI * 180.0 * i / SR));
        }
        float[] rawProbs = new float[]{0.10f, 0.70f, 0.10f, 0.10f};
        DspPhysicalGuard.SanitizationResult res = guard.sanitizeProbabilities(
                rawProbs, boostedSamples, (float[][]) null, null, 0.0010f, null
        );
        assertTrue("Bramka ciszy musi zadziałać dla rawRms < 0.002", res.isSilenceGate);
        assertEquals(1.0f, res.sanitizedProbs[2], 1e-6f);
        assertEquals(0.0f, res.sanitizedProbs[1], 1e-6f);
    }

    @Test
    public void testCoilWhineViaFlatTensorAndMetronomeRuleRemoved() {
        // M2: Wąskopasmowy Coil Whine w tensorze Mel -> weto scratching
        float[] samples = new float[N_SAMPLES];
        for (int i = 0; i < N_SAMPLES; i++) {
            samples[i] = (float) (0.15 * Math.sin(2.0 * Math.PI * 3200.0 * i / SR));
        }
        float[] flatTensor = new float[DspConstants.TENSOR_FLAT_SIZE];
        for (int t = 0; t < DspConstants.TIME_STEPS; t++) {
            for (int m = 0; m < DspConstants.N_MELS; m++) {
                flatTensor[m * DspConstants.TIME_STEPS + t] = (m == 80 || m == 81) ? 6.0f : -1.0f;
            }
        }
        float[] rawProbs = new float[]{0.05f, 0.05f, 0.10f, 0.80f};
        DspPhysicalGuard.SanitizationResult cwRes = guard.sanitizeProbabilities(
                rawProbs, samples, flatTensor, null, 0.10f, null
        );
        assertTrue("Wąskopasmowy ton w Mel musi zostać wykryty jako Coil Whine", cwRes.isCoilWhine);
        assertTrue("Coil Whine musi nałożyć weto na scratching", cwRes.vetoScratching);
        assertTrue(cwRes.sanitizedProbs[3] <= 0.02f);

        // Reguła metronomu usunięta (2026-12-21): regularne impulsy w Mel (co 30 ramek) nie ustawiają już flagi
        float[] metroTensor = new float[DspConstants.TENSOR_FLAT_SIZE];
        for (int t = 0; t < DspConstants.TIME_STEPS; t++) {
            boolean isBeat = (t >= 20 && (t - 20) % 30 == 0);
            for (int m = 0; m < DspConstants.N_MELS; m++) {
                metroTensor[m * DspConstants.TIME_STEPS + t] = isBeat ? 5.0f : -0.5f;
            }
        }
        float[] clickProbs = new float[]{0.05f, 0.80f, 0.10f, 0.05f};
        DspPhysicalGuard.SanitizationResult metroRes = guard.sanitizeProbabilities(
                clickProbs, samples, metroTensor, null, 0.10f, null
        );
        assertFalse("Reguła metronomu usunięta: flaga musi być zawsze false", metroRes.isPeriodicMetronome);
        assertFalse("Audyt weta nie może wspominać metronomu", metroRes.auditLog.contains("metro"));
    }

    @Test
    public void testStallBeepProtectedAgainstFanAndCityVeto() {
        // #62: Aktywny ton stojana (hasStallTone=true, brak rotacji) nie może być wetowany przez isFanOrPurifier ani isCityTrafficNoise
        float[] samples = new float[N_SAMPLES];
        for (int i = 0; i < N_SAMPLES; i++) {
            double t = (double) i / SR;
            // Silna składowa basowa/wentylatorowa + pisk stojana 1500 Hz
            samples[i] = (float) (0.20 * Math.sin(2.0 * Math.PI * 180.0 * t)
                    + 0.04 * Math.sin(2.0 * Math.PI * 1500.0 * t));
        }
        RpmHarmonicsAnalyzer.RpmResult rpmRes = new RpmHarmonicsAnalyzer.RpmResult(
                false, null, 0, 0f, 0f, true, 1500.0f, 0.15f
        );
        float[] rawProbs = new float[]{0.82f, 0.05f, 0.08f, 0.05f};
        DspPhysicalGuard.SanitizationResult res = guard.sanitizeProbabilities(rawProbs, samples, null, rpmRes);

        assertFalse("Aktywny stall tone (1500 Hz) nie może być wetowany przez isFanOrPurifier/isCityTrafficNoise", res.vetoBeeping);
        assertTrue("Prawdopodobieństwo beeping musi pozostać >= 0.80", res.sanitizedProbs[0] >= 0.80f);
    }

    // ===== Audyt 2026-12-16: M8 (crest vs szum Gaussa), M10 (stacjonarność f0), L2 (granice pasm) =====

    private static final float[] P_CLICK = new float[]{0.05f, 0.80f, 0.10f, 0.05f};

    /** Stacjonarny szum Gaussa: biały (fc <= 0) lub 1-biegunowy dolnoprzepustowy (kształt wentylatora 1/f^2). */
    private static float[] gaussNoise(double fc, long seed, double rms) {
        Random rnd = new Random(seed);
        double a = fc > 0 ? Math.exp(-2.0 * Math.PI * fc / SR) : 0.0;
        double[] y = new double[N_SAMPLES];
        double state = 0.0;
        for (int i = -4096; i < N_SAMPLES; i++) {
            state = a * state + rnd.nextGaussian();
            if (i >= 0) y[i] = state;
        }
        double mean = 0.0, sq = 0.0;
        for (double v : y) mean += v;
        mean /= N_SAMPLES;
        for (double v : y) sq += (v - mean) * (v - mean);
        double scale = rms / Math.sqrt(sq / N_SAMPLES);
        float[] out = new float[N_SAMPLES];
        for (int i = 0; i < N_SAMPLES; i++) out[i] = (float) ((y[i] - mean) * scale);
        return out;
    }

    private static float crestOf(float[] s) {
        double sq = 0.0;
        float peak = 0f;
        for (float v : s) {
            sq += (double) v * v;
            peak = Math.max(peak, Math.abs(v));
        }
        return (float) (peak / Math.sqrt(sq / s.length));
    }

    @Test
    public void testGaussianNoiseWithHighClickProbVetoed() {
        StringBuilder failures = new StringBuilder();
        for (double fc : new double[]{0.0, 100.0, 150.0, 200.0, 300.0}) {
            for (long seed = 0; seed < 10; seed++) {
                float[] y = gaussNoise(fc, 1000L + seed, 0.05);
                DspPhysicalGuard.SanitizationResult res = guard.sanitizeProbabilities(P_CLICK, y, null, null);
                if (res.sanitizedProbs[1] > 0.02f) {
                    failures.append(String.format(java.util.Locale.US, "(fc=%.0f, seed=%d, CF=%.2f, tr=%d) ",
                            fc, seed, res.crestFactor, res.transientPeakCount));
                }
            }
        }
        assertEquals("Szum Gaussa przepuszczony jako clicking: " + failures, 0, failures.length());
    }

    @Test
    public void testRealClickTrainOnNoiseNotVetoed() {
        int clickLen = (int) (0.012 * SR);
        double[] click = new double[clickLen];
        for (int k = 0; k < clickLen; k++) {
            click[k] = Math.exp(-k / (0.003 * SR)) * Math.sin(2.0 * Math.PI * 3000.0 * k / SR);
        }
        double[][] cases = {{0.0, 0}, {300.0, 0}, {150.0, 0}, {300.0, 1}};
        for (double[] c : cases) {
            boolean single = c[1] > 0.5;
            float[] y = gaussNoise(c[0], 7L, 0.05);
            Random rnd = new Random(8);
            int pos = single ? 30000 : 2000;
            while (pos + clickLen < N_SAMPLES) {
                for (int k = 0; k < clickLen; k++) y[pos + k] += (float) (0.30 * click[k]);
                if (single) break;
                pos += (int) (0.21 * SR) + rnd.nextInt(800) - 400;
            }
            float crest = crestOf(y);
            assertTrue("crest " + crest + " poza zakresem testu", crest >= 5.6f && crest <= 10.0f);
            DspPhysicalGuard.SanitizationResult res = guard.sanitizeProbabilities(P_CLICK, y, null, null);
            assertTrue("Prawdziwe kliki (fc=" + c[0] + ", single=" + single + ", CF=" + crest + ") nie mogą być wetowane: "
                    + res.auditLog, res.sanitizedProbs[1] >= 0.70f);
        }
    }

    @Test
    public void testFanShapedGaussianNoiseWithoutTransientsIsFan() {
        int eligible = 0;
        StringBuilder missed = new StringBuilder();
        for (long seed = 0; seed < 40; seed++) {
            float[] y = gaussNoise(150.0, 2000L + seed, 0.05);
            float[] zm = DspPhysicalGuard.removeDcOffset(y);
            if (DspPhysicalGuard.countTransientPeaks(zm, SR) != 0) continue;
            if (guard.computeSpectralBands(zm).spectralSlope > -1.80f) continue;
            eligible++;
            DspPhysicalGuard.SanitizationResult res = guard.sanitizeProbabilities(P_CLICK, y, null, null);
            if (!res.isAerodynamicFanOrPurifier) {
                missed.append(String.format(java.util.Locale.US, "(seed=%d, CF=%.2f) ", seed, res.crestFactor));
            }
        }
        assertTrue("Za mało okien spełniających warunki wstępne testu: " + eligible, eligible >= 5);
        assertEquals("Okna wentylatora odrzucone: " + missed, 0, missed.length());
    }

    private static float[] windageSignal(double vibDevHz, double vibRateHz) {
        Random rnd = new Random(0);
        double[] amps = {0.20, 0.12, 0.09, 0.06, 0.04};
        float[] s = new float[N_SAMPLES];
        double phase = 0.0;
        for (int i = 0; i < N_SAMPLES; i++) {
            double t = (double) i / SR;
            phase += 2.0 * Math.PI * (166.7 + vibDevHz * Math.sin(2.0 * Math.PI * vibRateHz * t)) / SR;
            double v = 0.0;
            for (int h = 0; h < amps.length; h++) v += amps[h] * Math.sin((h + 1) * phase);
            s[i] = (float) (v + 0.01 * rnd.nextGaussian());
        }
        return s;
    }

    @Test
    public void testEnterpriseWindageRequiresPitchStationarity() {
        float[] probs = new float[]{0.10f, 0.10f, 0.20f, 0.60f};
        DspPhysicalGuard.SanitizationResult steady = guard.sanitizeProbabilities(probs, windageSignal(0.0, 0.0), null, null);
        DspPhysicalGuard.SanitizationResult vibrato = guard.sanitizeProbabilities(probs, windageSignal(8.0, 0.5), null, null);
        assertTrue("Stacjonarny 166.7 Hz z harmonicznymi to windage 10k RPM", steady.isEnterpriseSpindleWindage);
        assertFalse("Vibrato +/-8 Hz nie może być uznane za windage (brak stacjonarności f0)", vibrato.isEnterpriseSpindleWindage);
    }

    @Test
    public void testSpectralBandEdgesMatchPythonMasks() {
        double bw = (double) SR / 2048.0;
        float[] tone28 = new float[N_SAMPLES];
        float[] tone900 = new float[N_SAMPLES];
        float[] tone929 = new float[N_SAMPLES];
        for (int i = 0; i < N_SAMPLES; i++) {
            tone28[i] = (float) (0.1 * Math.sin(2.0 * Math.PI * 28 * bw * i / SR));
            tone900[i] = (float) (0.1 * Math.sin(2.0 * Math.PI * 900 * bw * i / SR));
            tone929[i] = (float) (0.1 * Math.sin(2.0 * Math.PI * 929 * bw * i / SR));
        }
        // Python: 50-300 Hz = biny 5..27; bin 28 (301.5 Hz) leży poza pasmem niskim
        DspPhysicalGuard.SpectralBands b28 = guard.computeSpectralBands(tone28);
        assertTrue("Ton 301.5 Hz nie należy do pasma 50-300 Hz (lowRatio=" + b28.getLowFreqRatio() + ")",
                b28.getLowFreqRatio() < 0.5f);
        // Python: 50-10000 Hz = biny 5..928; bin 929 (10002 Hz) leży poza pasmem całkowitym
        float e900 = guard.computeSpectralBands(tone900).totalEnergy;
        float e929 = guard.computeSpectralBands(tone929).totalEnergy;
        assertTrue("Ton 10002 Hz nie należy do pasma 50-10000 Hz (ratio=" + (e929 / e900) + ")", e929 / e900 < 0.5f);
    }

    @Test
    public void testGaussianCrestReference() {
        // M8: parytet z gaussian_crest_reference / impulsive_crest_threshold w Pythonie
        assertEquals(4.713f, DspPhysicalGuard.gaussianCrestReference(66150), 0.01f);
        assertEquals(5.50f, DspPhysicalGuard.impulsiveCrestThreshold(66150), 0.02f);
        int above = 0;
        for (long seed = 0; seed < 200; seed++) {
            if (crestOf(gaussNoise(0.0, seed, 0.05)) >= DspPhysicalGuard.impulsiveCrestThreshold(N_SAMPLES)) above++;
        }
        assertTrue("Szum Gaussa przekracza próg impulsowy zbyt często: " + above + "/200", above < 4);
    }
}
