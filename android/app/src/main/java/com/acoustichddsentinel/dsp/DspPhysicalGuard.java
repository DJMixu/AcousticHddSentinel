package com.acoustichddsentinel.dsp;

import java.util.Arrays;

/**
 * Fizyczny Strażnik DSP (Digital Signal Processing Physical Guard).
 * Port z modułu badawczego ml/dsp_adversarial_guard.py zgodny z ADR-001 (Zero GC Churn).
 *
 * Odpowiada za weta fizyczne eliminujące fałszywe alarmy:
 * 1. Wentylatory PC / oczyszczacze (1/f slope <= -1.80, kurtoza < 4.5, brak transjentów) -> Weto clicking/scratching/beeping
 * 2. Przesterowania mikrofonu / clipping (maxFlatRun >= 3 i flatnessHigh < 0.08 na surowym sygnale sprzed boosta)
 *    -> Weto scratching/clicking (z wyjątkiem Smart Clipping Bypass) i beeping (z wyjątkiem isStrongStallTone)
 * 3. Coil Whine (wąskopasmowy pisk PWM) -> Weto scratching
 * 4. Periodyczny metronom (CV < 0.005, spójność widmowa > 0.96) -> Weto clicking/beeping
 * 5. Enterprise Spindle Windage (10k/15k RPM na 4096-FFT Welch, highFreq <= 0.12) -> Weto scratching
 * 6. Potwierdzona rotacja wrzeciona lub zakłócenia OOD -> Weto beeping (bez bezwarunkowego !hasStallTone - C4)
 */
public class DspPhysicalGuard {

    private static final int SR = DspConstants.SAMPLE_RATE; // 22050 Hz
    private static final float EPSILON = 1e-12f;

    private static final int FFT_BAND_SIZE = 2048;
    private static final int FFT_WINDAGE_SIZE = 4096;
    private static final int TRANSIENT_FRAME_LEN = 256;
    private static final int TRANSIENT_HOP = 128;
    private static final int STANDARD_TRANSIENT_FRAMES =
            (DspConstants.CHUNK_SAMPLES - TRANSIENT_FRAME_LEN) / TRANSIENT_HOP + 1; // 515

    private static final ThreadLocal<float[]> STATIC_HANN_2048 = ThreadLocal.withInitial(() -> {
        float[] w = new float[FFT_BAND_SIZE];
        for (int i = 0; i < FFT_BAND_SIZE; i++) {
            w[i] = 0.5f * (1.0f - (float) Math.cos(2.0 * Math.PI * i / FFT_BAND_SIZE));
        }
        return w;
    });
    private static final ThreadLocal<float[]> STATIC_REAL_2048 = ThreadLocal.withInitial(() -> new float[FFT_BAND_SIZE]);
    private static final ThreadLocal<float[]> STATIC_IMAG_2048 = ThreadLocal.withInitial(() -> new float[FFT_BAND_SIZE]);
    private static final ThreadLocal<double[]> STATIC_AVG_POWER_2048 = ThreadLocal.withInitial(() -> new double[FFT_BAND_SIZE / 2 + 1]);

    private final float[] hannWindow2048;
    private final float[] fftReal2048 = new float[FFT_BAND_SIZE];
    private final float[] fftImag2048 = new float[FFT_BAND_SIZE];
    private final double[] avgPower2048 = new double[FFT_BAND_SIZE / 2 + 1];

    private final float[] hannWindow4096;
    private final float[] fftReal4096 = new float[FFT_WINDAGE_SIZE];
    private final float[] fftImag4096 = new float[FFT_WINDAGE_SIZE];
    private final double[] avgPower4096 = new double[FFT_WINDAGE_SIZE / 2 + 1];
    private final float[] windageMedianScratch = new float[64];
    /** M10: własny analizator do testu stacjonarności f0 w wecie windage (współdzielone bufory FFT są synchronizowane). */
    private final RpmHarmonicsAnalyzer stationarityAnalyzer = new RpmHarmonicsAnalyzer();

    /**
     * M8 (audyt 2026-12-16): crest factor odniesiony do oczekiwanego maksimum szumu Gaussa sqrt(2 ln N).
     * Stały próg 4.2 leżał w rozkładzie zwykłego szumu (mediana 4.42 dla 66 150 próbek).
     * 1.167 * sqrt(2 ln 66150) = 5.50 (parytet z IMPULSIVE_CREST_RATIO w dsp_adversarial_guard.py).
     */
    public static final float IMPULSIVE_CREST_RATIO = 1.167f;
    /** Kurtoza szumu Gaussa = 3.0; impulsy głowic podnoszą ją powyżej 3.5. */
    public static final float IMPULSIVE_KURTOSIS = 3.5f;

    /** Oczekiwane maksimum |x|/sigma dla n próbek szumu Gaussa: sqrt(2 ln N). */
    public static float gaussianCrestReference(int nSamples) {
        return (float) Math.sqrt(2.0 * Math.log(Math.max(nSamples, 2)));
    }

    /** Próg crest factor, powyżej którego okno jest impulsowe, a nie gaussowskie (~5.5 dla 3 s). */
    public static float impulsiveCrestThreshold(int nSamples) {
        return IMPULSIVE_CREST_RATIO * gaussianCrestReference(nSamples);
    }

    /** Najmniejszy bin k z k * bw >= freqHz (odpowiednik maski numpy freqs >= freqHz). */
    private static int ceilBin(double freqHz, double binWidth) {
        return (int) Math.ceil(freqHz / binWidth - 1e-9);
    }

    /** Największy bin k z k * bw <= freqHz (odpowiednik maski numpy freqs <= freqHz). */
    private static int floorBin(double freqHz, double binWidth) {
        return (int) Math.floor(freqHz / binWidth + 1e-9);
    }

    private final float[] zeroMeanBuffer = new float[DspConstants.CHUNK_SAMPLES];
    private final float[] rawZeroMeanBuffer = new float[DspConstants.CHUNK_SAMPLES];
    private final float[] frameRmsBuffer = new float[STANDARD_TRANSIENT_FRAMES];
    private final float[] sortedRmsBuffer = new float[STANDARD_TRANSIENT_FRAMES];
    private final float[] absDevBuffer = new float[STANDARD_TRANSIENT_FRAMES];

    // Bufory Zero-GC dla cech Mel (128 x 259)
    private static final int N_MELS = DspConstants.N_MELS;
    private static final int T_STEPS = DspConstants.TIME_STEPS;
    private final float[] melSoftmax = new float[N_MELS * T_STEPS];
    private final float[] melFrameRms = new float[T_STEPS];
    private final float[] melMeanSpec = new float[N_MELS];
    private final float[] melColBuffer = new float[N_MELS];
    private final int[] melPeakIndices = new int[T_STEPS];
    private final float[] melTop6 = new float[6];

    public DspPhysicalGuard() {
        this.hannWindow2048 = new float[FFT_BAND_SIZE];
        for (int i = 0; i < FFT_BAND_SIZE; i++) {
            hannWindow2048[i] = 0.5f * (1.0f - (float) Math.cos(2.0 * Math.PI * i / FFT_BAND_SIZE));
        }
        this.hannWindow4096 = new float[FFT_WINDAGE_SIZE];
        for (int i = 0; i < FFT_WINDAGE_SIZE; i++) {
            hannWindow4096[i] = 0.5f * (1.0f - (float) Math.cos(2.0 * Math.PI * i / FFT_WINDAGE_SIZE));
        }
    }

    /**
     * Struktura przechowująca energie w kluczowych pasmach widmowych oraz metryki widmowe (flatnessHigh, spectralSlope).
     */
    public static class SpectralBands {
        public final float totalEnergy;     // 50 - 10000 Hz
        public final float lowFreqEnergy;   // 50 - 300 Hz
        public final float lowMidEnergy;    // 100 - 1500 Hz
        public final float highFreqEnergy;  // 4000 - 10000 Hz
        public final float midHighEnergy;   // >= 1000 Hz
        public final float flatnessHigh;    // 4000 - 10000 Hz (geomMean / arithMean)
        public final float spectralSlope;   // 100 - 4000 Hz (nachylenie log-log 1/f)

        public SpectralBands(float totalEnergy, float lowFreqEnergy, float lowMidEnergy, float highFreqEnergy) {
            this(totalEnergy, lowFreqEnergy, lowMidEnergy, highFreqEnergy, 0f, 1.0f, 0f);
        }

        public SpectralBands(
                float totalEnergy,
                float lowFreqEnergy,
                float lowMidEnergy,
                float highFreqEnergy,
                float midHighEnergy,
                float flatnessHigh,
                float spectralSlope
        ) {
            this.totalEnergy = totalEnergy;
            this.lowFreqEnergy = lowFreqEnergy;
            this.lowMidEnergy = lowMidEnergy;
            this.highFreqEnergy = highFreqEnergy;
            this.midHighEnergy = midHighEnergy;
            this.flatnessHigh = flatnessHigh;
            this.spectralSlope = spectralSlope;
        }

        public float getHighFreqFraction() {
            return (totalEnergy > EPSILON) ? (highFreqEnergy / totalEnergy) : 0f;
        }

        public float getLowFreqRatio() {
            return (totalEnergy > EPSILON) ? (lowFreqEnergy / totalEnergy) : 0f;
        }

        public float getLowMidRatio() {
            return (totalEnergy > EPSILON) ? (lowMidEnergy / totalEnergy) : 0f;
        }

        public float getMidHighRatio() {
            return (totalEnergy > EPSILON) ? (midHighEnergy / totalEnergy) : 0f;
        }
    }

    private static class MelFeatures {
        float narrowbandRatio;
        float temporalStability;
        float transientDensity;
        float interEventCv;
        int numEvents;
        float eventSpectralConsistency;
        boolean valid;
    }

    private final MelFeatures melFeaturesScratch = new MelFeatures();

    public static class SanitizationResult {
        public final float[] sanitizedProbs;
        public final float crestFactor;
        public final int transientPeakCount;
        public final boolean isAerodynamicFanOrPurifier;
        public final boolean isMicrophoneClipped;
        public final boolean smartClippingBypass;
        public final boolean vetoClicking;
        public final boolean vetoScratching;
        public final boolean vetoBeeping;
        public final boolean isCoilWhine;
        public final boolean isPeriodicMetronome;
        public final boolean isCityTrafficNoise;
        public final boolean isEnterpriseSpindleWindage;
        public final boolean isSilenceGate;
        public final float rawRms;
        public final String auditLog;

        public SanitizationResult(float[] sanitizedProbs, float crestFactor, int transientPeakCount,
                                  boolean isAerodynamicFanOrPurifier, boolean isMicrophoneClipped,
                                  boolean smartClippingBypass,
                                  boolean vetoClicking, boolean vetoScratching, boolean vetoBeeping,
                                  boolean isCoilWhine, boolean isPeriodicMetronome, boolean isCityTrafficNoise,
                                  boolean isEnterpriseSpindleWindage, boolean isSilenceGate, float rawRms,
                                  String auditLog) {
            this.sanitizedProbs = sanitizedProbs;
            this.crestFactor = crestFactor;
            this.transientPeakCount = transientPeakCount;
            this.isAerodynamicFanOrPurifier = isAerodynamicFanOrPurifier;
            this.isMicrophoneClipped = isMicrophoneClipped;
            this.smartClippingBypass = smartClippingBypass;
            this.vetoClicking = vetoClicking;
            this.vetoScratching = vetoScratching;
            this.vetoBeeping = vetoBeeping;
            this.isCoilWhine = isCoilWhine;
            this.isPeriodicMetronome = isPeriodicMetronome;
            this.isCityTrafficNoise = isCityTrafficNoise;
            this.isEnterpriseSpindleWindage = isEnterpriseSpindleWindage;
            this.isSilenceGate = isSilenceGate;
            this.rawRms = rawRms;
            this.auditLog = auditLog;
        }

        // Konstruktor 10-arg wstecznie kompatybilny
        public SanitizationResult(float[] sanitizedProbs, float crestFactor, int transientPeakCount,
                                  boolean isAerodynamicFanOrPurifier, boolean isMicrophoneClipped,
                                  boolean smartClippingBypass,
                                  boolean vetoClicking, boolean vetoScratching, boolean vetoBeeping,
                                  String auditLog) {
            this(sanitizedProbs, crestFactor, transientPeakCount, isAerodynamicFanOrPurifier,
                 isMicrophoneClipped, smartClippingBypass, vetoClicking, vetoScratching, vetoBeeping,
                 false, false, false, false, false, 0f, auditLog);
        }

        // Konstruktor 9-arg wstecznie kompatybilny
        public SanitizationResult(float[] sanitizedProbs, float crestFactor, int transientPeakCount,
                                  boolean isAerodynamicFanOrPurifier, boolean isMicrophoneClipped,
                                  boolean vetoClicking, boolean vetoScratching, boolean vetoBeeping,
                                  String auditLog) {
            this(sanitizedProbs, crestFactor, transientPeakCount, isAerodynamicFanOrPurifier,
                 isMicrophoneClipped, false, vetoClicking, vetoScratching, vetoBeeping,
                 false, false, false, false, false, 0f, auditLog);
        }
    }

    public synchronized SanitizationResult sanitizeProbabilities(
            float[] rawProbs,
            float[] rawSamples,
            float[][] zNormLogMel,
            RpmHarmonicsAnalyzer.RpmResult rpmRes
    ) {
        return sanitizeProbabilitiesCore(rawProbs, rawSamples, zNormLogMel, null, rpmRes, -1.0f, null);
    }

    public synchronized SanitizationResult sanitizeProbabilities(
            float[] rawProbs,
            float[] rawSamples,
            float[][] zNormLogMel,
            RpmHarmonicsAnalyzer.RpmResult rpmRes,
            float rawRms
    ) {
        return sanitizeProbabilitiesCore(rawProbs, rawSamples, zNormLogMel, null, rpmRes, rawRms, null);
    }

    public synchronized SanitizationResult sanitizeProbabilities(
            float[] rawProbs,
            float[] rawSamples,
            float[][] zNormLogMel,
            RpmHarmonicsAnalyzer.RpmResult rpmRes,
            float rawRms,
            float[] preBoostSamples
    ) {
        return sanitizeProbabilitiesCore(rawProbs, rawSamples, zNormLogMel, null, rpmRes, rawRms, preBoostSamples);
    }

    /**
     * Przeciążenie Zero-GC przyjmujące spłaszczony tensor [3 * 128 * 259] z AudioPreprocessor (kanał 0 = Log-Mel).
     */
    public synchronized SanitizationResult sanitizeProbabilities(
            float[] rawProbs,
            float[] rawSamples,
            float[] flatTensor,
            RpmHarmonicsAnalyzer.RpmResult rpmRes,
            float rawRms,
            float[] preBoostSamples
    ) {
        return sanitizeProbabilitiesCore(rawProbs, rawSamples, null, flatTensor, rpmRes, rawRms, preBoostSamples);
    }

    private SanitizationResult sanitizeProbabilitiesCore(
            float[] rawProbs,
            float[] rawSamples,
            float[][] zNormLogMel,
            float[] flatTensor,
            RpmHarmonicsAnalyzer.RpmResult rpmRes,
            float rawRms,
            float[] preBoostSamples
    ) {
        if (rawProbs == null || rawProbs.length < 4 || rawSamples == null || rawSamples.length == 0) {
            return new SanitizationResult(rawProbs, 0f, 0, false, false, false,
                    false, false, false, false, false, false, false, false, 0f, "Brak danych");
        }

        // 1. Usunięcie DC offsetu in-place do prealokowanego bufora (Zero-GC dla 66150 próbek)
        float[] samples = (rawSamples.length == DspConstants.CHUNK_SAMPLES)
                ? removeDcOffsetInto(rawSamples, zeroMeanBuffer)
                : removeDcOffset(rawSamples);

        // 2. Bramka ciszy ADR-001 (H3): sprawdzamy zarówno rawRms sprzed boosta, jak i rms bufora roboczego
        float rms = computeRms(samples);
        float effectiveRawRms = (rawRms >= 0.0f && Float.isFinite(rawRms)) ? rawRms : rms;

        if (effectiveRawRms < DspConstants.RMS_SILENCE_THRESHOLD || rms < DspConstants.RMS_SILENCE_THRESHOLD) {
            float[] silentProbs = new float[]{0.0f, 0.0f, 1.0f, 0.0f};
            return new SanitizationResult(
                    silentProbs,
                    0f,
                    0,
                    false,
                    false,
                    false,
                    rawProbs[1] > 0.05f,
                    rawProbs[3] > 0.05f,
                    rawProbs[0] > 0.05f,
                    false, false, false, false, true, effectiveRawRms,
                    String.format(java.util.Locale.US,
                            "[Cisza / brak sygnału: rawRMS=%.5f (rms=%.5f) < %.4f - wymuszono zero prawdopodobieństwa awarii]",
                            effectiveRawRms, rms, DspConstants.RMS_SILENCE_THRESHOLD)
            );
        }

        float peak = computePeak(samples);
        float crestFactor = peak / Math.max(rms, EPSILON);
        float kurtosis = computeKurtosis(samples, rms);
        int transientCount = countTransientPeaksInternal(samples, SR);

        // 3. Pojedynczy przebieg FFT Radix-2 dla pasm, flatnessHigh i nachylenia 1/f
        SpectralBands bands = computeSpectralBands(samples);
        float highFreqFraction = bands.getHighFreqFraction();
        float lowFreqRatio = bands.getLowFreqRatio();

        boolean isFanOrPurifier = isAerodynamicFanOrPurifier(samples, crestFactor, transientCount, kurtosis, bands);
        boolean isCityTrafficNoise = (lowFreqRatio > 0.75f && highFreqFraction < 0.035f);

        // 4. Detekcja przesterowania mikrofonu na surowym sygnale sprzed boosta (H3)
        boolean isClipped;
        if (preBoostSamples != null && preBoostSamples.length > 0) {
            float[] rawClean = (preBoostSamples.length == DspConstants.CHUNK_SAMPLES)
                    ? removeDcOffsetInto(preBoostSamples, rawZeroMeanBuffer)
                    : removeDcOffset(preBoostSamples);
            float rawCleanRms = computeRms(rawClean);
            if (rawCleanRms < DspConstants.RMS_SILENCE_THRESHOLD) {
                isClipped = false;
            } else {
                float rawPeak = computePeak(rawClean);
                float rawCrest = rawPeak / Math.max(rawCleanRms, EPSILON);
                SpectralBands rawBands = computeSpectralBands(rawClean);
                isClipped = isMicrophoneClipped(rawClean, rawPeak, rawCrest, rawBands.flatnessHigh);
            }
        } else {
            isClipped = isMicrophoneClipped(samples, peak, crestFactor, bands.flatnessHigh);
        }

        // 5. Detekcja cech Mel (Coil Whine & Metronom) Zero-GC
        MelFeatures melFeats = extractMelFeatures(zNormLogMel, flatTensor);
        boolean isCoilWhine = detectCoilWhine(melFeats, bands, crestFactor, transientCount);
        boolean isPeriodicMetronome = detectPeriodicMetronome(melFeats);

        // 6. Enterprise Spindle Windage (10k/15k RPM) sprawdzane tylko gdy scratching jest istotny
        boolean isEnterpriseWindage = false;
        if (rawProbs[3] > 0.25f && rawProbs[3] > Math.max(rawProbs[1], rawProbs[0])) {
            isEnterpriseWindage = detectEnterpriseSpindleWindage(samples, melFeats, transientCount, highFreqFraction);
        }

        // Smart Clipping Bypass dla ekstremalnych kolizji głowic (Crash Stop)
        boolean smartClippingBypass = (crestFactor >= 4.5f && highFreqFraction > 0.18f);
        boolean effectiveClippingVeto = isClipped && !smartClippingBypass;

        float[] probs = Arrays.copyOf(rawProbs, rawProbs.length);
        boolean vetoClicking = false;
        boolean vetoScratching = false;
        boolean vetoBeeping = false;
        StringBuilder audit = new StringBuilder();

        // Indeksy klas: 0: beeping, 1: clicking, 2: normal, 3: scratching

        // WETO 1: CLICKING (indeks 1)
        // M8: transjent musi być impulsowy (crest ponad oczekiwane maksimum Gaussa lub kurtoza > 3.5);
        // sam licznik transjentów fałszywie reaguje na kolorowy szum Gaussa (np. wentylator 1/f^2).
        boolean hasClickingTransients = transientCount >= 1
                && (crestFactor >= impulsiveCrestThreshold(samples.length) || kurtosis >= IMPULSIVE_KURTOSIS);
        boolean vetoClickingCondition = (!hasClickingTransients)
                || isFanOrPurifier
                || isPeriodicMetronome
                || effectiveClippingVeto
                || (isCityTrafficNoise && (crestFactor < 4.0f || (crestFactor < 5.0f && kurtosis < 4.5f && highFreqFraction < 0.005f)));

        if (vetoClickingCondition) {
            if (probs[1] > 0.05f) {
                vetoClicking = true;
                float confiscated = probs[1] - 0.01f;
                probs[1] = 0.01f;
                probs[2] += confiscated;
                audit.append(String.format(java.util.Locale.US,
                        "[Weto CLICKING: CF=%.2f, transients=%d, fan=%b, metro=%b, clipped=%b (bypass=%b), cityNoise=%b] ",
                        crestFactor, transientCount, isFanOrPurifier, isPeriodicMetronome, isClipped, smartClippingBypass, isCityTrafficNoise));
            }
        } else if (isClipped && smartClippingBypass) {
            audit.append(String.format(java.util.Locale.US,
                    "[Smart Clipping Bypass dla CLICKING: CF=%.2f, highFreq=%.1f%% - potwierdzono uderzenie Crash Stop] ",
                    crestFactor, highFreqFraction * 100.0f));
        }

        // WETO 2: SCRATCHING (indeks 3)
        boolean vetoScratchingCondition = effectiveClippingVeto
                || isCoilWhine
                || isEnterpriseWindage
                || (isCityTrafficNoise && probs[3] < 0.40f)
                || (isFanOrPurifier && highFreqFraction < 0.15f);

        if (vetoScratchingCondition) {
            if (probs[3] > 0.05f) {
                vetoScratching = true;
                float confiscated = probs[3] - 0.01f;
                probs[3] = 0.01f;
                probs[2] += confiscated;
                audit.append(String.format(java.util.Locale.US,
                        "[Weto SCRATCHING: clipped=%b (bypass=%b), cw=%b, windage=%b, cityNoise=%b, highFreq=%.1f%%] ",
                        isClipped, smartClippingBypass, isCoilWhine, isEnterpriseWindage, isCityTrafficNoise, highFreqFraction * 100.0f));
            }
        } else if (isClipped && smartClippingBypass) {
            audit.append(String.format(java.util.Locale.US,
                    "[Smart Clipping Bypass dla SCRATCHING: CF=%.2f, highFreq=%.1f%% - potwierdzono ostre tarcie głowic] ",
                    crestFactor, highFreqFraction * 100.0f));
        }

        // WETO 3: BEEPING (indeks 0) — C4: brak bezwarunkowego !hasStallTone!
        boolean hasNormalRotation = (rpmRes != null && rpmRes.hasRotation);
        boolean hasStallTone = (rpmRes != null && rpmRes.hasStallBeep && rpmRes.stallBeepFreqHz >= 1050.0f);
        boolean isStrongStallTone = hasStallTone && !hasNormalRotation;

        boolean vetoBeepingCondition = hasNormalRotation
                || (!hasStallTone && isFanOrPurifier)
                || isPeriodicMetronome
                || (!isStrongStallTone && effectiveClippingVeto)
                || (!hasStallTone && isCityTrafficNoise);

        if (vetoBeepingCondition) {
            if (probs[0] > 0.05f) {
                vetoBeeping = true;
                float confiscated = probs[0] - 0.01f;
                probs[0] = 0.01f;
                probs[2] += confiscated;
                audit.append(String.format(java.util.Locale.US,
                        "[Weto BEEPING: rot=%b, stallTone=%b (strong=%b), fan=%b, metro=%b, clipped=%b, cityNoise=%b] ",
                        hasNormalRotation, hasStallTone, isStrongStallTone, isFanOrPurifier, isPeriodicMetronome, isClipped, isCityTrafficNoise));
            }
        }

        // 7. Renormalizacja prawdopodobieństw do 1.0
        float sum = 0f;
        for (float p : probs) {
            if (Float.isFinite(p) && p > 0f) {
                sum += p;
            }
        }
        if (sum > EPSILON) {
            float invSum = 1.0f / sum;
            for (int i = 0; i < probs.length; i++) {
                float val = Float.isFinite(probs[i]) ? Math.max(probs[i], 0f) : 0f;
                probs[i] = val * invSum;
            }
        }

        return new SanitizationResult(
                probs,
                crestFactor,
                transientCount,
                isFanOrPurifier,
                isClipped,
                smartClippingBypass,
                vetoClicking,
                vetoScratching,
                vetoBeeping,
                isCoilWhine,
                isPeriodicMetronome,
                isCityTrafficNoise,
                isEnterpriseWindage,
                false,
                effectiveRawRms,
                audit.toString().trim()
        );
    }

    /**
     * Oblicza energie pasmowe, płaskość widma >4 kHz (flatnessHigh) i nachylenie 1/f (spectralSlope) w jednym przebiegu FFT.
     */
    public synchronized SpectralBands computeSpectralBands(float[] zeroMeanSamples) {
        if (zeroMeanSamples == null || zeroMeanSamples.length < FFT_BAND_SIZE) {
            return new SpectralBands(0f, 0f, 0f, 0f, 0f, 1.0f, 0f);
        }

        int step = FFT_BAND_SIZE / 2; // 1024
        int nSteps = (zeroMeanSamples.length - FFT_BAND_SIZE) / step + 1;
        if (nSteps <= 0) {
            return new SpectralBands(0f, 0f, 0f, 0f, 0f, 1.0f, 0f);
        }

        // L2: granice pasm jak maski numpy w _compute_spectral_bands: dolna ceil, górna floor (bez Math.round)
        double binWidth = (double) SR / FFT_BAND_SIZE; // 22050 / 2048 ≈ 10.7666 Hz
        int bin50 = Math.max(0, ceilBin(50.0, binWidth));            // 5
        int bin300 = Math.min(FFT_BAND_SIZE / 2, floorBin(300.0, binWidth));   // 27
        int bin100 = Math.max(1, ceilBin(100.0, binWidth));          // 10
        int bin1000 = Math.max(1, ceilBin(1000.0, binWidth));        // 93
        int bin1500 = Math.min(FFT_BAND_SIZE / 2, floorBin(1500.0, binWidth)); // 139
        int bin4000 = Math.max(1, ceilBin(4000.0, binWidth));        // 372 (dolna granica pasma wysokiego)
        int bin4000Slope = Math.min(FFT_BAND_SIZE / 2, floorBin(4000.0, binWidth)); // 371 (górna granica nachylenia)
        int bin10000 = Math.min(FFT_BAND_SIZE / 2, floorBin(10000.0, binWidth)); // 928

        double accTotal = 0.0;
        double accLow = 0.0;
        double accLowMid = 0.0;
        double accHigh = 0.0;
        double accMidHigh = 0.0;

        int halfFft = FFT_BAND_SIZE / 2;
        Arrays.fill(avgPower2048, 0.0);

        for (int s = 0; s < nSteps; s++) {
            int offset = s * step;
            for (int i = 0; i < FFT_BAND_SIZE; i++) {
                fftReal2048[i] = zeroMeanSamples[offset + i] * hannWindow2048[i];
                fftImag2048[i] = 0f;
            }

            fftRadix2(fftReal2048, fftImag2048, FFT_BAND_SIZE);

            for (int k = 0; k <= halfFft; k++) {
                double pwr = (double) fftReal2048[k] * fftReal2048[k] + (double) fftImag2048[k] * fftImag2048[k];
                avgPower2048[k] += pwr;
                if (k >= bin50 && k <= bin10000) accTotal += pwr;
                if (k >= bin50 && k <= bin300) accLow += pwr;
                if (k >= bin100 && k <= bin1500) accLowMid += pwr;
                if (k >= bin4000 && k <= bin10000) accHigh += pwr;
                if (k >= bin1000 && k <= bin10000) accMidHigh += pwr;
            }
        }

        double norm = (double) nSteps * FFT_BAND_SIZE;
        for (int k = 0; k <= halfFft; k++) {
            avgPower2048[k] /= norm;
        }

        // Płaskość widmowa (Spectral Flatness = geomMean / arithMean) w 4000-10000 Hz
        double sumLogHigh = 0.0;
        double sumArithHigh = 0.0;
        int highCount = 0;
        for (int k = bin4000; k <= bin10000; k++) {
            double p = avgPower2048[k] + 1e-12;
            sumLogHigh += Math.log(p);
            sumArithHigh += p;
            highCount++;
        }
        float flatnessHigh = 1.0f;
        if (highCount > 0 && sumArithHigh > 0.0) {
            double geomMean = Math.exp(sumLogHigh / highCount);
            double arithMean = sumArithHigh / highCount;
            flatnessHigh = (float) Math.min(1.0, Math.max(0.0, geomMean / arithMean));
        }

        // Regresja liniowa nachylenia 1/f w skali log-log (100 - 4000 Hz)
        double sumX = 0.0, sumY = 0.0, sumXX = 0.0, sumXY = 0.0;
        int slopeN = 0;
        for (int k = bin100; k <= bin4000Slope; k++) {
            double x = Math.log(k * binWidth);
            double y = Math.log(avgPower2048[k] + 1e-12);
            sumX += x;
            sumY += y;
            sumXX += x * x;
            sumXY += x * y;
            slopeN++;
        }
        float spectralSlope = 0.0f;
        if (slopeN > 8) {
            double denom = slopeN * sumXX - sumX * sumX;
            if (Math.abs(denom) > 1e-12) {
                spectralSlope = (float) ((slopeN * sumXY - sumX * sumY) / denom);
            }
        }

        return new SpectralBands(
                (float) (accTotal / norm),
                (float) (accLow / norm),
                (float) (accLowMid / norm),
                (float) (accHigh / norm),
                (float) (accMidHigh / norm),
                flatnessHigh,
                spectralSlope
        );
    }

    private MelFeatures extractMelFeatures(float[][] zNormLogMel, float[] flatTensor) {
        MelFeatures mf = melFeaturesScratch;
        mf.valid = false;
        boolean has2D = (zNormLogMel != null && zNormLogMel.length >= N_MELS && zNormLogMel[0] != null && zNormLogMel[0].length >= T_STEPS);
        boolean hasFlat = (flatTensor != null && flatTensor.length >= N_MELS * T_STEPS);
        if (!has2D && !hasFlat) {
            return mf;
        }

        Arrays.fill(melMeanSpec, 0f);
        double narrowSum = 0.0;
        double rmsSum = 0.0;

        for (int t = 0; t < T_STEPS; t++) {
            float maxVal = -Float.MAX_VALUE;
            double frameSq = 0.0;
            for (int m = 0; m < N_MELS; m++) {
                float v = has2D ? zNormLogMel[m][t] : flatTensor[m * T_STEPS + t];
                if (!Float.isFinite(v)) v = 0f;
                melColBuffer[m] = v;
                if (v > maxVal) maxVal = v;
                frameSq += (double) v * v;
            }
            melFrameRms[t] = (float) Math.sqrt(frameSq / N_MELS + 1e-8);
            rmsSum += melFrameRms[t];

            double expSum = 0.0;
            for (int m = 0; m < N_MELS; m++) {
                float e = (float) Math.exp(melColBuffer[m] - maxVal);
                melColBuffer[m] = e;
                expSum += e;
            }
            float invExpSum = (float) (1.0 / (expSum + 1e-8));
            Arrays.fill(melTop6, 0f);
            for (int m = 0; m < N_MELS; m++) {
                float p = melColBuffer[m] * invExpSum;
                melSoftmax[m * T_STEPS + t] = p;
                melMeanSpec[m] += p;
                // Wstawienie do top-6
                if (p > melTop6[0]) {
                    melTop6[0] = p;
                    Arrays.sort(melTop6);
                }
            }
            double top6Sum = 0.0;
            for (float v : melTop6) top6Sum += v;
            narrowSum += top6Sum;
        }

        mf.narrowbandRatio = (float) (narrowSum / T_STEPS);

        double meanNormSq = 0.0;
        for (int m = 0; m < N_MELS; m++) {
            melMeanSpec[m] /= T_STEPS;
            meanNormSq += (double) melMeanSpec[m] * melMeanSpec[m];
        }
        double meanNorm = Math.sqrt(meanNormSq) + 1e-8;

        double simSum = 0.0;
        for (int t = 0; t < T_STEPS; t++) {
            double dot = 0.0;
            double colNormSq = 0.0;
            for (int m = 0; m < N_MELS; m++) {
                float p = melSoftmax[m * T_STEPS + t];
                dot += (double) p * melMeanSpec[m];
                colNormSq += (double) p * p;
            }
            simSum += dot / ((Math.sqrt(colNormSq) + 1e-8) * meanNorm);
        }
        mf.temporalStability = (float) (simSum / T_STEPS);

        // Detekcja impulsów na melFrameRms (mediana + 1.8 * std)
        float meanRms = (float) (rmsSum / T_STEPS);
        double varRms = 0.0;
        for (int t = 0; t < T_STEPS; t++) {
            double d = melFrameRms[t] - meanRms;
            varRms += d * d;
        }
        float stdRms = (float) Math.sqrt(varRms / T_STEPS);
        System.arraycopy(melFrameRms, 0, sortedRmsBuffer, 0, T_STEPS);
        Arrays.sort(sortedRmsBuffer, 0, T_STEPS);
        float medianRms = sortedRmsBuffer[T_STEPS / 2];
        float thresh = medianRms + 1.8f * stdRms;

        int numEvents = 0;
        for (int t = 1; t < T_STEPS - 1; t++) {
            if (melFrameRms[t] > thresh && melFrameRms[t] > melFrameRms[t - 1] && melFrameRms[t] > melFrameRms[t + 1]) {
                melPeakIndices[numEvents++] = t;
            }
        }
        mf.numEvents = numEvents;
        mf.transientDensity = (float) numEvents / T_STEPS;

        if (numEvents >= 3) {
            double intMean = (double) (melPeakIndices[numEvents - 1] - melPeakIndices[0]) / (numEvents - 1);
            double intVar = 0.0;
            for (int i = 0; i < numEvents - 1; i++) {
                double diff = (melPeakIndices[i + 1] - melPeakIndices[i]) - intMean;
                intVar += diff * diff;
            }
            double intStd = Math.sqrt(intVar / (numEvents - 1));
            mf.interEventCv = (float) (intStd / (intMean + 1e-8));
        } else {
            mf.interEventCv = 1.0f;
        }

        if (numEvents >= 2) {
            double consSum = 0.0;
            for (int i = 0; i < numEvents - 1; i++) {
                int tA = melPeakIndices[i];
                int tB = melPeakIndices[i + 1];
                double dot = 0.0, nA = 0.0, nB = 0.0;
                for (int m = 0; m < N_MELS; m++) {
                    float a = melSoftmax[m * T_STEPS + tA];
                    float b = melSoftmax[m * T_STEPS + tB];
                    dot += (double) a * b;
                    nA += (double) a * a;
                    nB += (double) b * b;
                }
                consSum += dot / ((Math.sqrt(nA) + 1e-8) * (Math.sqrt(nB) + 1e-8));
            }
            mf.eventSpectralConsistency = (float) (consSum / (numEvents - 1));
        } else {
            mf.eventSpectralConsistency = 0.0f;
        }

        mf.valid = true;
        return mf;
    }

    private boolean detectCoilWhine(MelFeatures mf, SpectralBands bands, float crestFactor, int transientCount) {
        if (mf.valid) {
            return mf.narrowbandRatio > 0.22f
                    && mf.temporalStability > 0.93f
                    && mf.transientDensity < 0.012f;
        }
        // Fallback na avgPower2048 gdy brak tensora Mel: wąskopasmowy ton >= 2 kHz bez transjentów
        if (transientCount > 0 || crestFactor >= 2.2f || bands.totalEnergy <= EPSILON) {
            return false;
        }
        double binWidth = (double) SR / FFT_BAND_SIZE;
        int bin2000 = Math.max(1, ceilBin(2000.0, binWidth));
        int halfFft = FFT_BAND_SIZE / 2;
        double sumTotal = 1e-12;
        Arrays.fill(melTop6, 0f);
        int maxBin = 0;
        double maxPwr = 0.0;
        for (int k = 1; k <= halfFft; k++) {
            double p = avgPower2048[k];
            sumTotal += p;
            if (p > maxPwr) {
                maxPwr = p;
                maxBin = k;
            }
            if ((float) p > melTop6[0]) {
                melTop6[0] = (float) p;
                Arrays.sort(melTop6);
            }
        }
        double top6Sum = 0.0;
        for (float v : melTop6) top6Sum += v;
        return maxBin >= bin2000 && (top6Sum / sumTotal) > 0.45;
    }

    private static boolean detectPeriodicMetronome(MelFeatures mf) {
        if (!mf.valid) {
            return false;
        }
        return mf.numEvents >= 3
                && mf.interEventCv < 0.005f
                && mf.eventSpectralConsistency > 0.96f;
    }

    private boolean detectEnterpriseSpindleWindage(float[] zeroMeanSamples, MelFeatures mf, int transientCount, float highFreqFraction) {
        if (highFreqFraction > 0.12f || transientCount > 8) {
            return false;
        }
        if (mf.valid && (mf.temporalStability < 0.80f || mf.transientDensity > 0.12f)) {
            return false;
        }
        if (zeroMeanSamples == null || zeroMeanSamples.length < FFT_WINDAGE_SIZE) {
            return false;
        }

        int step = FFT_WINDAGE_SIZE / 2;
        int nSteps = (zeroMeanSamples.length - FFT_WINDAGE_SIZE) / step + 1;
        if (nSteps <= 0) {
            return false;
        }

        int halfFft = FFT_WINDAGE_SIZE / 2;
        Arrays.fill(avgPower4096, 0.0);

        for (int s = 0; s < nSteps; s++) {
            int offset = s * step;
            for (int i = 0; i < FFT_WINDAGE_SIZE; i++) {
                fftReal4096[i] = zeroMeanSamples[offset + i] * hannWindow4096[i];
                fftImag4096[i] = 0f;
            }
            fftRadix2(fftReal4096, fftImag4096, FFT_WINDAGE_SIZE);
            for (int k = 0; k <= halfFft; k++) {
                double pwr = (double) fftReal4096[k] * fftReal4096[k] + (double) fftImag4096[k] * fftImag4096[k];
                avgPower4096[k] += pwr;
            }
        }
        double invNorm = 1.0 / ((double) nSteps * FFT_WINDAGE_SIZE);
        for (int k = 0; k <= halfFft; k++) {
            avgPower4096[k] = Math.sqrt(avgPower4096[k] * invNorm);
        }

        // L1/M10: okna jak maski numpy w is_enterprise_spindle_windage (dolna ceil, górna floor)
        double binWidth = (double) SR / FFT_WINDAGE_SIZE;
        for (float fCand : WINDAGE_F0_CANDIDATES) {
            int bMin = Math.max(1, ceilBin(fCand - 6.0, binWidth));
            int bMax = Math.min(halfFft - 1, floorBin(fCand + 6.0, binWidth));
            if (bMin > bMax) {
                continue;
            }
            int bestBin = bMin;
            double bestVal = 0.0;
            for (int b = bMin; b <= bMax; b++) {
                if (avgPower4096[b] > bestVal) {
                    bestVal = avgPower4096[b];
                    bestBin = b;
                }
            }
            float f0Bg = computeWindageLocalMedian(binWidth, fCand, 25.0, 6.0, halfFft);
            if (bestVal / Math.max(f0Bg, 1e-12) < 2.2) {
                continue;
            }
            double f0 = bestBin * binWidth;
            int harmonicsFound = 0;
            for (int h = 2; h <= 5; h++) {
                double target = f0 * h;
                int hMin = Math.max(1, ceilBin(target - 6.0, binWidth));
                int hMax = Math.min(halfFft - 1, floorBin(target + 6.0, binWidth));
                if (hMin > hMax) {
                    continue;
                }
                double hPeak = 0.0;
                for (int b = hMin; b <= hMax; b++) {
                    if (avgPower4096[b] > hPeak) {
                        hPeak = avgPower4096[b];
                    }
                }
                float hBg = computeWindageLocalMedian(binWidth, target, 30.0, 6.0, halfFft);
                if (hPeak / Math.max(hBg, 1e-12) > 1.65) {
                    harmonicsFound++;
                }
            }
            // M10: parytet z Pythonem — wymagana stacjonarność f0 w czasie (odrzuca vibrato / syreny)
            if (harmonicsFound >= 2
                    && stationarityAnalyzer.verifyTemporalPitchStationarity(zeroMeanSamples, 0f, (float) f0)) {
                return true;
            }
        }
        return false;
    }

    private static final float[] WINDAGE_F0_CANDIDATES = new float[]{166.7f, 250.0f};

    private float computeWindageLocalMedian(double binWidth, double centerHz, double radiusHz, double excludeHz, int halfFft) {
        int bMin = Math.max(0, ceilBin(centerHz - radiusHz, binWidth));
        int bMax = Math.min(halfFft, floorBin(centerHz + radiusHz, binWidth));
        int count = 0;
        for (int b = bMin; b <= bMax; b++) {
            if (Math.abs(b * binWidth - centerHz) > excludeHz && count < windageMedianScratch.length) {
                windageMedianScratch[count++] = (float) avgPower4096[b];
            }
        }
        if (count == 0) return 1e-12f;
        Arrays.sort(windageMedianScratch, 0, count);
        if ((count & 1) == 1) {
            return windageMedianScratch[count / 2];
        }
        return 0.5f * (windageMedianScratch[count / 2 - 1] + windageMedianScratch[count / 2]);
    }

    public static float[] removeDcOffsetInto(float[] raw, float[] dst) {
        if (raw == null || raw.length == 0 || dst == null) return dst;
        double sum = 0.0;
        int finiteCount = 0;
        for (int i = 0; i < raw.length; i++) {
            float v = raw[i];
            if (Float.isFinite(v)) {
                sum += v;
                finiteCount++;
            }
        }
        float mean = finiteCount > 0 ? (float) (sum / finiteCount) : 0.0f;
        for (int i = 0; i < raw.length; i++) {
            float v = raw[i];
            dst[i] = Float.isFinite(v) ? (v - mean) : 0.0f;
        }
        return dst;
    }

    public static float[] removeDcOffset(float[] raw) {
        if (raw == null || raw.length == 0) return new float[0];
        float[] out = new float[raw.length];
        return removeDcOffsetInto(raw, out);
    }

    private static float computeRms(float[] samples) {
        double sumSq = 0.0;
        for (float s : samples) {
            if (Float.isFinite(s)) {
                sumSq += (double) s * s;
            }
        }
        return (float) Math.sqrt(sumSq / Math.max(1, samples.length));
    }

    private static float computePeak(float[] samples) {
        float peak = 0f;
        for (float s : samples) {
            if (Float.isFinite(s)) {
                float abs = Math.abs(s);
                if (abs > peak) peak = abs;
            }
        }
        return peak;
    }

    private static float computeKurtosis(float[] zeroMeanSamples, float rms) {
        if (zeroMeanSamples == null || zeroMeanSamples.length == 0 || rms <= EPSILON) {
            return 3.0f;
        }
        double sum4 = 0.0;
        for (float s : zeroMeanSamples) {
            double v = Float.isFinite(s) ? s : 0.0;
            double v2 = v * v;
            sum4 += v2 * v2;
        }
        double m4 = sum4 / zeroMeanSamples.length;
        double var = (double) rms * rms;
        return (float) (m4 / Math.max(var * var, 1e-24));
    }

    private int countTransientPeaksInternal(float[] zeroMeanSamples, int sr) {
        int nFrames = (zeroMeanSamples.length - TRANSIENT_FRAME_LEN) / TRANSIENT_HOP + 1;
        if (nFrames < 4) return 0;

        boolean usePrealloc = (nFrames <= STANDARD_TRANSIENT_FRAMES);
        float[] frameRms = usePrealloc ? frameRmsBuffer : new float[nFrames];
        float[] sorted = usePrealloc ? sortedRmsBuffer : new float[nFrames];
        float[] absDev = usePrealloc ? absDevBuffer : new float[nFrames];

        return countTransientPeaksCore(zeroMeanSamples, sr, nFrames, frameRms, sorted, absDev);
    }

    public static int countTransientPeaks(float[] zeroMeanSamples, int sr) {
        if (zeroMeanSamples == null || zeroMeanSamples.length < TRANSIENT_FRAME_LEN) return 0;
        int nFrames = (zeroMeanSamples.length - TRANSIENT_FRAME_LEN) / TRANSIENT_HOP + 1;
        if (nFrames < 4) return 0;
        return countTransientPeaksCore(
                zeroMeanSamples, sr, nFrames,
                new float[nFrames], new float[nFrames], new float[nFrames]
        );
    }

    private static int countTransientPeaksCore(
            float[] zeroMeanSamples,
            int sr,
            int nFrames,
            float[] frameRms,
            float[] sorted,
            float[] absDev
    ) {
        for (int f = 0; f < nFrames; f++) {
            int offset = f * TRANSIENT_HOP;
            double sumSq = 0.0;
            for (int i = 0; i < TRANSIENT_FRAME_LEN; i++) {
                float s = zeroMeanSamples[offset + i];
                sumSq += (double) s * s;
            }
            float val = (float) Math.sqrt(sumSq / TRANSIENT_FRAME_LEN);
            frameRms[f] = val;
            sorted[f] = val;
        }

        Arrays.sort(sorted, 0, nFrames);
        float median = ((nFrames & 1) == 1)
                ? sorted[nFrames / 2]
                : 0.5f * (sorted[nFrames / 2 - 1] + sorted[nFrames / 2]);

        for (int f = 0; f < nFrames; f++) {
            absDev[f] = Math.abs(frameRms[f] - median);
        }
        Arrays.sort(absDev, 0, nFrames);
        float absDevMedian = ((nFrames & 1) == 1)
                ? absDev[nFrames / 2]
                : 0.5f * (absDev[nFrames / 2 - 1] + absDev[nFrames / 2]);
        float madSigma = 1.4826f * absDevMedian;

        float threshold = Math.max(median * 1.6f, median + 3.5f * madSigma);

        int minFrameDistance = (int) (0.080f * sr / TRANSIENT_HOP);
        int transientCount = 0;
        int lastPeakFrame = -minFrameDistance;

        for (int f = 1; f < nFrames - 1; f++) {
            if (frameRms[f] > threshold && frameRms[f] > frameRms[f - 1] && frameRms[f] > frameRms[f + 1]) {
                if (f - lastPeakFrame >= minFrameDistance) {
                    transientCount++;
                    lastPeakFrame = f;
                }
            }
        }
        return transientCount;
    }

    public static boolean isAerodynamicFanOrPurifier(float[] zeroMeanSamples, float crestFactor, int transientCount, SpectralBands bands) {
        float rms = (zeroMeanSamples != null && zeroMeanSamples.length > 0) ? computeRms(zeroMeanSamples) : 0.0f;
        float kurtosis = computeKurtosis(zeroMeanSamples, rms);
        return isAerodynamicFanOrPurifier(zeroMeanSamples, crestFactor, transientCount, kurtosis, bands);
    }

    public static boolean isAerodynamicFanOrPurifier(
            float[] zeroMeanSamples,
            float crestFactor,
            int transientCount,
            float kurtosis,
            SpectralBands bands
    ) {
        // M8: crest względem sqrt(2 ln N) zamiast stałego 4.2 (mieszczącego się w rozkładzie szumu Gaussa)
        int nSamples = (zeroMeanSamples != null) ? zeroMeanSamples.length : DspConstants.CHUNK_SAMPLES;
        if (crestFactor >= impulsiveCrestThreshold(nSamples) || transientCount >= 1 || kurtosis >= 4.5f) {
            return false;
        }
        if (bands == null || bands.totalEnergy < EPSILON) {
            return false;
        }

        float highRatio = bands.getHighFreqFraction();
        float lowMidRatio = bands.getLowMidRatio();
        float midHighRatio = bands.getMidHighRatio();

        if (highRatio > 0.15f || midHighRatio > 0.50f) {
            return false;
        }

        return (bands.spectralSlope <= -1.80f)
                || (lowMidRatio > 0.70f && highRatio < 0.04f && crestFactor < 4.0f);
    }

    public static boolean isAerodynamicFanOrPurifier(float[] zeroMeanSamples, float crestFactor, int transientCount) {
        if (zeroMeanSamples == null || zeroMeanSamples.length < FFT_BAND_SIZE) return false;
        if (crestFactor >= impulsiveCrestThreshold(zeroMeanSamples.length) || transientCount >= 1) return false;

        float rms = computeRms(zeroMeanSamples);
        float kurtosis = computeKurtosis(zeroMeanSamples, rms);
        if (kurtosis >= 4.5f) return false;

        float lowMidEnergy = computeBandEnergy(zeroMeanSamples, SR, 100.0f, 1500.0f);
        float highEnergy = computeBandEnergy(zeroMeanSamples, SR, 4000.0f, 10000.0f);
        float midHighEnergy = computeBandEnergy(zeroMeanSamples, SR, 1000.0f, 10000.0f);
        float totalEnergy = computeBandEnergy(zeroMeanSamples, SR, 50.0f, 10000.0f);
        if (totalEnergy < EPSILON) return false;

        float highRatio = highEnergy / totalEnergy;
        float lowMidRatio = lowMidEnergy / totalEnergy;
        float midHighRatio = midHighEnergy / totalEnergy;
        if (highRatio > 0.15f || midHighRatio > 0.50f) return false;

        float slope = computeStaticSpectralSlope(zeroMeanSamples, SR);
        return (slope <= -1.80f) || (lowMidRatio > 0.70f && highRatio < 0.04f && crestFactor < 4.0f);
    }

    public static boolean isMicrophoneClipped(float[] zeroMeanSamples, float peak, float crestFactor) {
        float flatnessHigh = computeStaticHighFlatness(zeroMeanSamples, SR);
        return isMicrophoneClipped(zeroMeanSamples, peak, crestFactor, flatnessHigh);
    }

    /**
     * Sprawdza przesterowanie mikrofonu (H3):
     * wymaga maxFlatRun >= 3 i niskiej płaskości widmowej flatnessHigh < 0.08f
     * z bezpiecznikiem crestFactor >= 3.2f && flatnessHigh > 0.18f && clipRatio < 0.05f,
     * aby czysta sinusoida o peak >= 0.35f nie wyzwalała fałszywego clippingu.
     */
    public static boolean isMicrophoneClipped(float[] zeroMeanSamples, float peak, float crestFactor, float flatnessHigh) {
        if (zeroMeanSamples == null || zeroMeanSamples.length == 0 || peak < 0.35f) {
            return false;
        }

        float railThresh = 0.985f * peak;
        int clippedSamples = 0;
        int maxFlatRun = 0;
        int currentFlatRun = 0;

        for (float s : zeroMeanSamples) {
            if (Math.abs(s) >= railThresh) {
                clippedSamples++;
                currentFlatRun++;
                if (currentFlatRun > maxFlatRun) {
                    maxFlatRun = currentFlatRun;
                }
            } else {
                currentFlatRun = 0;
            }
        }

        float clipRatio = (float) clippedSamples / zeroMeanSamples.length;
        if (crestFactor >= 3.2f && flatnessHigh > 0.18f && clipRatio < 0.05f) {
            return false;
        }

        return maxFlatRun >= 3 && (clipRatio > 0.02f || crestFactor < 2.5f) && flatnessHigh < 0.08f;
    }

    public static float computeHighFrequencyEnergyFraction(float[] samples, int sr, float cutoffHz) {
        float highEnergy = computeBandEnergy(samples, sr, cutoffHz, 10000.0f);
        float totalEnergy = computeBandEnergy(samples, sr, 50.0f, 10000.0f);
        if (totalEnergy < EPSILON) return 0f;
        return highEnergy / totalEnergy;
    }

    /**
     * Oblicza przybliżoną energię w określonym paśmie częstotliwości za pomocą prealokowanych buforów ThreadLocal (Zero-GC).
     */
    public static float computeBandEnergy(float[] samples, int sr, float fLow, float fHigh) {
        if (samples == null || samples.length < FFT_BAND_SIZE) return 0f;
        int nFft = FFT_BAND_SIZE;
        int step = nFft / 2;
        int nSteps = (samples.length - nFft) / step + 1;
        if (nSteps <= 0) return 0f;

        double binWidth = (double) sr / nFft;
        int binLow = Math.max(0, ceilBin(fLow, binWidth));
        int binHigh = Math.min(nFft / 2, floorBin(fHigh, binWidth));

        float[] window = STATIC_HANN_2048.get();
        float[] real = STATIC_REAL_2048.get();
        float[] imag = STATIC_IMAG_2048.get();
        double totalBandPower = 0.0;

        for (int s = 0; s < nSteps; s++) {
            int offset = s * step;
            for (int i = 0; i < nFft; i++) {
                real[i] = samples[offset + i] * window[i];
                imag[i] = 0f;
            }

            fftRadix2(real, imag, nFft);

            for (int k = binLow; k <= binHigh; k++) {
                totalBandPower += (double) real[k] * real[k] + (double) imag[k] * imag[k];
            }
        }

        return (float) (totalBandPower / ((double) nSteps * nFft));
    }

    private static float computeStaticHighFlatness(float[] samples, int sr) {
        if (samples == null || samples.length < FFT_BAND_SIZE) return 1.0f;
        int nFft = FFT_BAND_SIZE;
        int step = nFft / 2;
        int nSteps = (samples.length - nFft) / step + 1;
        if (nSteps <= 0) return 1.0f;

        double binWidth = (double) sr / nFft;
        int bin4000 = Math.max(1, ceilBin(4000.0, binWidth));
        int bin10000 = Math.min(nFft / 2, floorBin(10000.0, binWidth));

        float[] window = STATIC_HANN_2048.get();
        float[] real = STATIC_REAL_2048.get();
        float[] imag = STATIC_IMAG_2048.get();
        double[] avgPow = STATIC_AVG_POWER_2048.get();
        Arrays.fill(avgPow, 0.0);

        for (int s = 0; s < nSteps; s++) {
            int offset = s * step;
            for (int i = 0; i < nFft; i++) {
                real[i] = samples[offset + i] * window[i];
                imag[i] = 0f;
            }
            fftRadix2(real, imag, nFft);
            for (int k = bin4000; k <= bin10000; k++) {
                avgPow[k] += (double) real[k] * real[k] + (double) imag[k] * imag[k];
            }
        }
        double norm = (double) nSteps * nFft;
        double sumLog = 0.0, sumArith = 0.0;
        int count = 0;
        for (int k = bin4000; k <= bin10000; k++) {
            double p = (avgPow[k] / norm) + 1e-12;
            sumLog += Math.log(p);
            sumArith += p;
            count++;
        }
        if (count == 0 || sumArith <= 0.0) return 1.0f;
        return (float) Math.min(1.0, Math.max(0.0, Math.exp(sumLog / count) / (sumArith / count)));
    }

    private static float computeStaticSpectralSlope(float[] samples, int sr) {
        if (samples == null || samples.length < FFT_BAND_SIZE) return 0f;
        int nFft = FFT_BAND_SIZE;
        int step = nFft / 2;
        int nSteps = (samples.length - nFft) / step + 1;
        if (nSteps <= 0) return 0f;

        double binWidth = (double) sr / nFft;
        int bin100 = Math.max(1, ceilBin(100.0, binWidth));
        int bin4000 = Math.min(nFft / 2, floorBin(4000.0, binWidth));

        float[] window = STATIC_HANN_2048.get();
        float[] real = STATIC_REAL_2048.get();
        float[] imag = STATIC_IMAG_2048.get();
        double[] avgPow = STATIC_AVG_POWER_2048.get();
        Arrays.fill(avgPow, 0.0);

        for (int s = 0; s < nSteps; s++) {
            int offset = s * step;
            for (int i = 0; i < nFft; i++) {
                real[i] = samples[offset + i] * window[i];
                imag[i] = 0f;
            }
            fftRadix2(real, imag, nFft);
            for (int k = bin100; k <= bin4000; k++) {
                avgPow[k] += (double) real[k] * real[k] + (double) imag[k] * imag[k];
            }
        }
        double norm = (double) nSteps * nFft;
        double sumX = 0.0, sumY = 0.0, sumXX = 0.0, sumXY = 0.0;
        int n = 0;
        for (int k = bin100; k <= bin4000; k++) {
            double x = Math.log(k * binWidth);
            double y = Math.log((avgPow[k] / norm) + 1e-12);
            sumX += x;
            sumY += y;
            sumXX += x * x;
            sumXY += x * y;
            n++;
        }
        if (n <= 8) return 0f;
        double denom = n * sumXX - sumX * sumX;
        return (Math.abs(denom) > 1e-12) ? (float) ((n * sumXY - sumX * sumY) / denom) : 0f;
    }

    private static void fftRadix2(float[] real, float[] imag, int n) {
        int j = 0;
        for (int i = 0; i < n - 1; i++) {
            if (i < j) {
                float tr = real[i]; real[i] = real[j]; real[j] = tr;
                float ti = imag[i]; imag[i] = imag[j]; imag[j] = ti;
            }
            int k = n >> 1;
            while (k <= j) {
                j -= k;
                k >>= 1;
            }
            j += k;
        }

        for (int len = 2; len <= n; len <<= 1) {
            int half = len >> 1;
            double angle = -2.0 * Math.PI / len;
            double wStepR = Math.cos(angle);
            double wStepI = Math.sin(angle);

            for (int i = 0; i < n; i += len) {
                double wR = 1.0;
                double wI = 0.0;

                for (int k = 0; k < half; k++) {
                    int pos = i + k;
                    int pair = pos + half;

                    float vr = (float) (real[pair] * wR - imag[pair] * wI);
                    float vi = (float) (real[pair] * wI + imag[pair] * wR);

                    float ur = real[pos];
                    float ui = imag[pos];

                    real[pos] = ur + vr;
                    imag[pos] = ui + vi;
                    real[pair] = ur - vr;
                    imag[pair] = ui - vi;

                    double nextWR = wR * wStepR - wI * wStepI;
                    double nextWI = wR * wStepI + wI * wStepR;
                    wR = nextWR;
                    wI = nextWI;
                }
            }
        }
    }
}
